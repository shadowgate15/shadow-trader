"""The evaluate-change loop's orchestration: ``run(world, limits)``.

It owns the protocol, the judgement, the stops and the Ledger. Every side
effect except git goes through the :class:`~loop.world.World`.
"""

import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from loop import frozen, git, ledger, proposal, report, resume, sessions
from loop.judge import PROFITABLE, SAFE, SeedResult, aggregate, criteria, read_seed
from loop.outcomes import (
    BASELINE,
    BELOW_THRESHOLD,
    FAILED,
    FROZEN_SNAPSHOT,
    KEPT,
    NO_FURTHER_CHANGE,
    REJECTED,
    REJECTIONS,
    RUFF,
    SESSION_ERROR,
    TESTS,
    TIMEOUT,
    TRAIN_ERROR,
    TY,
    StopReason,
)
from loop.sessions import SessionResult
from loop.world import World

MAIN = "main"
WORKTREES = Path(".claude") / "worktrees"
DATA = Path("data") / "loop"


@dataclass(frozen=True)
class Limits:
    """How far a run may go; set by the loop's flags (see :mod:`loop.cli`)."""

    max_iterations: int
    max_rejections: int
    seeds: tuple[int, ...]
    jobs: int


# The checks after implement, in order. Each is named by the reason code its
# failure rejects with (see World.run_check).
CHECKS = (TESTS, RUFF, TY)

# The frozen tests' check, run after CHECKS; its failure is frozen_snapshot.
FROZEN_CHECK = "frozen"
# Scoring an iteration may take this many times the baseline's scoring time.
SCORE_TIMEOUT_MULTIPLE = 2


@dataclass(frozen=True)
class RunResult:
    run_id: str
    branch: str
    worktree: Path
    stop: StopReason


class PreflightError(Exception):
    """The machine or checkout can't run the loop; nothing was changed."""


class ScoringError(Exception):
    """A seed's ``train`` or ``evaluate`` failed."""


@dataclass(frozen=True)
class _Run:
    """One run's fixed names and places."""

    repo: Path
    run_id: str

    @property
    def branch(self) -> str:
        return f"loop/{self.run_id}"

    @property
    def worktree(self) -> Path:
        return self.repo / WORKTREES / f"loop-{self.run_id}"

    @property
    def data(self) -> Path:
        return self.repo / DATA / self.run_id

    def iter_dir(self, n: int) -> Path:
        return self.data / f"iter-{n:03d}"

    def seed_out(self, n: int, seed: int) -> Path:
        return self.iter_dir(n) / f"seed-{seed}"

    def ref(self, n: int) -> str:
        """Where a rejected iteration's code is kept (never pushed)."""
        return f"refs/loop/{self.run_id}/iter-{n}"


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def preflight(world: World, repo: Path) -> None:
    """Fail fast, before touching anything, if the loop can't run here."""
    problems = []
    if not git.is_clean(repo):
        problems.append(f"the working tree at {repo} is not clean")
    if not world.gh_authenticated():
        problems.append("gh is not authenticated (run `gh auth login`)")
    if not world.claude_available():
        problems.append("claude is not on PATH")
    if problems:
        raise PreflightError("preflight failed: " + "; ".join(problems))
    if not sessions.deny_won(world.run_session(repo, sessions.probe())):
        raise PreflightError(
            "preflight failed: in a claude -p probe, a narrow deny rule did not "
            "override a broad allow rule, so the sessions' deny lists can't be "
            "trusted"
        )


def _run_id(now: datetime) -> str:
    return now.strftime("%Y%m%d-%H%M%S")


def _score(
    world: World,
    run: _Run,
    n: int,
    limits: Limits,
    deadline: datetime | None = None,
) -> list[tuple[SeedResult, dict]]:
    """Score the worktree on every seed, ``limits.jobs`` at a time, stopping
    any seed still running at ``deadline``."""
    outs = {seed: run.seed_out(n, seed) for seed in limits.seeds}

    def score(seed: int) -> bool:
        return world.score_seed(run.worktree, seed, outs[seed], deadline)

    with ThreadPoolExecutor(max_workers=limits.jobs) as pool:
        done = dict(zip(outs, pool.map(score, outs), strict=True))
    failed = [seed for seed, ok in done.items() if not ok]
    if failed:
        raise ScoringError(
            f"scoring failed for seeds {failed}; logs are under {outs[failed[0]]}"
        )
    return [read_seed(outs[seed]) for seed in limits.seeds]


def _baseline(world: World, run: _Run, limits: Limits, commit: str) -> dict:
    """Score ``main`` as iteration 0, the baseline Incumbent, into record 0."""
    started = world.now()
    _say(f"scoring the baseline on seeds {list(limits.seeds)}")
    scored = _score(world, run, 0, limits)
    ended = world.now()
    seeds = [s for s, _ in scored]
    buy_and_hold = scored[0][1]
    drifted = [s.seed for s, h in scored if h != buy_and_hold]
    if drifted:
        raise PreflightError(
            "preflight failed: the baseline's buy-and-hold differs from seed "
            f"{seeds[0].seed}'s on seeds {drifted}, so it can't guard later "
            "iterations (it should not depend on the seed)"
        )
    agg = aggregate(seeds)
    crit = criteria(seeds, agg, buy_and_hold)
    return {
        "n": 0,
        "issue": None,
        "lever": None,
        "started": started.isoformat(),
        "ended": ended.isoformat(),
        "incumbent_before": None,
        "commit": commit,
        "seeds": [asdict(s) for s in seeds],
        "aggregate": {**asdict(agg), "delta": None, "threshold": None},
        "outcome": BASELINE,
        "reason": None,
        "detail": None,
        "criteria": {k: asdict(c) for k, c in crit.items()},
        "profitable": all(crit[k].passed for k in PROFITABLE),
        "safe": all(crit[k].passed for k in SAFE),
        "buy_and_hold": buy_and_hold,
        "frozen_tests_hash": frozen.tree_hash(run.worktree / frozen.TESTS),
        "bars_hash": frozen.tree_hash(run.repo / frozen.BARS),
        "wall_time": {"score": (ended - started).total_seconds()},
        "sessions": [],
    }


def _record(run: _Run, record: dict) -> None:
    """Append ``record`` to the Ledger, commit it on the branch and push."""
    paths = ledger.append(run.worktree, record, run.run_id)
    git.commit(run.worktree, paths, f"loop: ledger record {record['n']}")
    git.push(run.worktree, run.branch)


class _Reject(Exception):
    """Ends an iteration early with a reason code."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


class _Iteration:
    """One iteration, from diagnose to its closed issue. :meth:`run` returns its
    Ledger record; afterwards the branch holds the change only if it was kept.

    The protocol: diagnose -> check the Proposal -> implement -> check its
    commits (none may touch a frozen path) -> pytest -> ruff -> ty -> the
    frozen checks -> score every seed (within twice the baseline's time) ->
    check buy-and-hold against the baseline's -> keep, or keep the code under
    a ref and reset to the pre-iteration HEAD -> close the issue.
    """

    def __init__(
        self, world: World, run: _Run, limits: Limits, records: list[dict]
    ) -> None:
        self.world, self.loop_run, self.limits = world, run, limits
        self.n = records[-1]["n"] + 1
        self.baseline = records[0]
        self.incumbent = ledger.incumbent(records)
        self.head = git.rev(run.worktree)
        self.dir = run.iter_dir(self.n)
        self.issue: proposal.Issue | None = None
        self.record: dict = {
            "n": self.n,
            "issue": None,
            "lever": None,
            "started": None,
            "ended": None,
            "incumbent_before": self.incumbent["commit"],
            "commit": None,
            "seeds": [],
            "aggregate": None,
            "outcome": None,
            "reason": None,
            "detail": None,
            "criteria": None,
            "profitable": None,
            "safe": None,
            "wall_time": {},
            "sessions": [],
        }

    def run(self) -> dict:
        r = self.record
        r["started"] = self.world.now().isoformat()
        try:
            self._diagnose()
            self._implement()
            self._checks()
            self._decide(self._score())
        except _Reject as e:
            r["outcome"], r["reason"], r["detail"] = FAILED, e.reason, e.detail
        if r["outcome"] != KEPT:
            self._reset()
        if self.issue is not None:
            self.world.close_issue(
                self.issue.number,
                proposal.closing_comment(r, self._where()),
                proposal.LABEL,
            )
        r["ended"] = self.world.now().isoformat()
        return r

    def _session(self, session: sessions.Session) -> SessionResult:
        started = self.world.now()
        result = self.world.run_session(self.loop_run.worktree, session)
        seconds = (self.world.now() - started).total_seconds()
        self.record["wall_time"][session.name] = seconds
        self.record["sessions"].append(result.ledger(session.name, seconds))
        if not result.ok:
            raise _Reject(
                result.reason, f"the {session.name} session ended {result.subtype}"
            )
        return result

    def _diagnose(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        log = self.dir / "diagnose.json"
        out = self._session(sessions.diagnose(self.n, self.loop_run.run_id, log))
        o = out.structured_output or {}
        if o.get("no_further_change") is True:
            raise _Reject(NO_FURTHER_CHANGE, str(o.get("reason") or "no reason"))
        number = o.get("issue")
        if not isinstance(number, int) or isinstance(number, bool):
            raise _Reject(SESSION_ERROR, "diagnose returned no issue number")
        issue = self.world.read_issue(number)
        if issue is not None:
            self.issue = issue
            self.record["issue"] = {
                "number": issue.number,
                "url": issue.url,
                "title": issue.title,
            }
            self.record["lever"] = proposal.lever(issue)
        problems = proposal.problems(issue, self.n)
        if problems:
            detail = f"issue #{number} is not a valid Proposal: " + "; ".join(problems)
            raise _Reject(SESSION_ERROR, detail)

    def _implement(self) -> None:
        assert self.issue is not None
        log = self.dir / "implement.json"
        self._session(sessions.implement(self.issue.number, log))
        wt = self.loop_run.worktree
        if not git.commits_since(wt, self.head):
            raise _Reject(SESSION_ERROR, "implement made no commit")
        if not git.is_clean(wt):
            raise _Reject(SESSION_ERROR, "implement left the tree dirty")
        self.record["commit"] = git.rev(wt)
        touched = [p for p in git.touched_paths(wt, self.head) if frozen.is_frozen(p)]
        if touched:
            detail = "implement's commits touch frozen paths: " + ", ".join(touched)
            raise _Reject(FROZEN_SNAPSHOT, detail)

    def _checks(self) -> None:
        started = self.world.now()
        try:
            for check in CHECKS:
                log = self.dir / f"check-{check}.log"
                if not self.world.run_check(self.loop_run.worktree, check, log):
                    raise _Reject(check, f"`{check}` failed; see {log}")
            self._frozen_checks()
        finally:
            seconds = (self.world.now() - started).total_seconds()
            self.record["wall_time"]["checks"] = seconds

    def _frozen_checks(self) -> None:
        """The frozen tests are as at baseline and pass, and so are the Bars."""
        wt = self.loop_run.worktree
        if frozen.tree_hash(wt / frozen.TESTS) != self.baseline["frozen_tests_hash"]:
            raise _Reject(FROZEN_SNAPSHOT, f"`{frozen.TESTS}` changed since baseline")
        log = self.dir / f"check-{FROZEN_CHECK}.log"
        if not self.world.run_check(wt, FROZEN_CHECK, log):
            raise _Reject(FROZEN_SNAPSHOT, f"the frozen tests failed; see {log}")
        bars = self.loop_run.repo / frozen.BARS
        if frozen.tree_hash(bars) != self.baseline["bars_hash"]:
            raise _Reject(FROZEN_SNAPSHOT, f"`{frozen.BARS}` changed since baseline")

    def _score(self) -> list[tuple[SeedResult, dict]]:
        cap = SCORE_TIMEOUT_MULTIPLE * self.baseline["wall_time"]["score"]
        started = self.world.now()
        deadline = started + timedelta(seconds=cap)
        _say(f"iteration {self.n}: scoring on seeds {list(self.limits.seeds)}")
        failed: ScoringError | None = None
        try:
            scored = _score(self.world, self.loop_run, self.n, self.limits, deadline)
        except ScoringError as e:
            failed = e
        seconds = (self.world.now() - started).total_seconds()
        self.record["wall_time"]["score"] = seconds
        if seconds > cap:
            raise _Reject(TIMEOUT, f"scoring took {seconds:,.0f}s, over {cap:,.0f}s")
        if failed is not None:
            raise _Reject(TRAIN_ERROR, str(failed)) from failed
        buy_and_hold = self.baseline["buy_and_hold"]
        drifted = [s.seed for s, h in scored if h != buy_and_hold]
        if drifted:
            detail = f"buy-and-hold differs from the baseline's on seeds {drifted}"
            raise _Reject(FROZEN_SNAPSHOT, detail)
        return scored

    def _decide(self, scored: list[tuple[SeedResult, dict]]) -> None:
        """Keep iff mean_new - mean_inc > 2 sqrt(SE_new^2 + SE_inc^2), reusing
        the Incumbent's per-seed results."""
        r = self.record
        seeds = [s for s, _ in scored]
        agg = aggregate(seeds)
        inc = self.incumbent["aggregate"]
        delta = agg.mean - inc["mean"]
        threshold = 2 * math.sqrt(agg.se**2 + inc["se"] ** 2)
        crit = criteria(seeds, agg, self.baseline["buy_and_hold"])
        r["seeds"] = [asdict(s) for s in seeds]
        r["aggregate"] = {**asdict(agg), "delta": delta, "threshold": threshold}
        r["criteria"] = {k: asdict(c) for k, c in crit.items()}
        r["profitable"] = all(crit[k].passed for k in PROFITABLE)
        r["safe"] = all(crit[k].passed for k in SAFE)
        if delta > threshold:
            r["outcome"] = KEPT
        else:
            r["outcome"], r["reason"] = REJECTED, BELOW_THRESHOLD
            r["detail"] = f"delta {delta:,.1f} is not above {threshold:,.1f}"

    def _reset(self) -> None:
        """Keep any new code under the iteration's ref, then put the branch back
        at its pre-iteration HEAD."""
        wt = self.loop_run.worktree
        if git.commits_since(wt, self.head):
            commit = git.rev(wt)
            self.record["commit"] = commit
            git.set_ref(wt, self.loop_run.ref(self.n), commit)
        git.reset_hard(wt, self.head)

    def _where(self) -> str:
        commit = self.record["commit"]
        if commit is None:
            return "no commit"
        if self.record["outcome"] == KEPT:
            return f"kept on `{self.loop_run.branch}` at {commit}"
        return f"not kept; the code is under `{self.loop_run.ref(self.n)}` at {commit}"


def _rejection_streak(records: list[dict]) -> int:
    streak = 0
    for r in reversed(records):
        if r["outcome"] not in REJECTIONS:
            break
        streak += 1
    return streak


def stop_reason(records: list[dict], limits: Limits) -> StopReason | None:
    """The stop rule the Ledger so far meets, if any. Success is judged on the
    Incumbent only, so a rejected configuration never ends the loop."""
    inc = ledger.incumbent(records)
    if inc["profitable"] and inc["safe"]:
        return StopReason.SUCCESS
    last = records[-1]
    if last["reason"] == NO_FURTHER_CHANGE:
        return StopReason.NO_FURTHER_CHANGE
    if _rejection_streak(records) >= limits.max_rejections:
        return StopReason.REJECTIONS
    if last["n"] >= limits.max_iterations:
        return StopReason.ITERATION_CAP
    return None


def _prune(run: _Run, records: list[dict]) -> None:
    """Keep model zips only for the Incumbent and the latest iteration, and no
    viewer HTML at all."""
    keep = {
        run.iter_dir(ledger.incumbent(records)["n"]),
        run.iter_dir(records[-1]["n"]),
    }
    for path in run.data.glob("iter-*/seed-*/*"):
        old_model = path.suffix == ".zip" and path.parent.parent not in keep
        if old_model or path.suffix == ".html":
            path.unlink()


def _report(world: World, run: _Run, records: list[dict], stop: StopReason) -> None:
    """Commit and push ``loop/report.md``, then open the run's one draft PR with
    the report as its body. The PR is never merged here.

    Idempotent, so resuming a run that already reported changes nothing: an
    unchanged report is not committed again, and no second PR is opened.
    """
    path = report.write(run.worktree, records, run.run_id, stop.value)
    if not git.is_clean(run.worktree):
        git.commit(run.worktree, [path], "loop: final report")
    git.push(run.worktree, run.branch)
    url = world.find_pr(run.branch)
    if url is None:
        title = report.title(run.run_id, stop.value)
        url = world.open_draft_pr(run.branch, title, run.worktree / path)
    _say(f"draft PR: {url}")


def _resume(world: World, this: _Run) -> list[dict]:
    """The records already on the run's branch, after discarding any abandoned
    attempt at the next iteration (see :mod:`loop.resume`)."""
    _say(f"resuming run {this.run_id}: branch {this.branch} at {this.worktree}")
    try:
        return resume.restart(
            world, this.repo, this.worktree, this.branch, this.iter_dir
        )
    except resume.ResumeError as e:
        raise PreflightError(f"cannot resume run {this.run_id}: {e}") from e


def run(
    world: World,
    limits: Limits,
    repo: Path | None = None,
    resume_id: str | None = None,
) -> RunResult:
    """Run the loop from the clean ``main`` checkout at ``repo`` (default: here),
    or pick up the interrupted run ``resume_id``."""
    repo = (repo or Path.cwd()).resolve()
    preflight(world, repo)
    if resume_id is None:
        this = _Run(repo, _run_id(world.now()))
        _say(f"run {this.run_id}: branch {this.branch} at {this.worktree}")
        git.add_worktree(repo, this.worktree, this.branch, git.rev(repo, MAIN))
        records = []
    else:
        this = _Run(repo, resume_id)
        records = _resume(world, this)
    if not records:
        _record(this, _baseline(world, this, limits, git.rev(this.worktree)))
        records = ledger.read(this.worktree)
        _prune(this, records)
    while (stop := stop_reason(records, limits)) is None:
        record = _Iteration(world, this, limits, records).run()
        _say(f"iteration {record['n']}: {record['outcome']} ({record['reason']})")
        _record(this, record)
        records = ledger.read(this.worktree)
        _prune(this, records)
    _report(world, this, records, stop)
    return RunResult(this.run_id, this.branch, this.worktree, stop)
