"""The evaluate-change loop's orchestration: ``run(world, limits)``.

It owns the protocol, the judgement, the stops and the Ledger. Every side
effect except git goes through the :class:`~loop.world.World`.
"""

import enum
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from loop import git, ledger
from loop.judge import PROFITABLE, SAFE, aggregate, criteria, read_seed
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


class StopReason(enum.StrEnum):
    SUCCESS = "success"


@dataclass(frozen=True)
class RunResult:
    run_id: str
    branch: str
    worktree: Path
    stop: StopReason | None  # None: stopped before any stop rule applied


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

    def seed_out(self, n: int, seed: int) -> Path:
        return self.repo / DATA / self.run_id / f"iter-{n:03d}" / f"seed-{seed}"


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


def _run_id(now: datetime) -> str:
    return now.strftime("%Y%m%d-%H%M%S")


def _score(world: World, run: _Run, n: int, limits: Limits) -> list:
    """Score the worktree on every seed, ``limits.jobs`` at a time."""
    outs = {seed: run.seed_out(n, seed) for seed in limits.seeds}
    with ThreadPoolExecutor(max_workers=limits.jobs) as pool:
        done = dict(
            zip(
                outs,
                pool.map(lambda s: world.score_seed(run.worktree, s, outs[s]), outs),
                strict=True,
            )
        )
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
    hold = scored[0][1]
    agg = aggregate(seeds)
    crit = criteria(seeds, agg, hold)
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
        "outcome": "baseline",
        "reason": None,
        "criteria": {k: asdict(c) for k, c in crit.items()},
        "profitable": all(crit[k].passed for k in PROFITABLE),
        "safe": all(crit[k].passed for k in SAFE),
        "buy_and_hold": hold,
        "wall_time": {"score": (ended - started).total_seconds()},
        "sessions": [],
    }


def _record(run: _Run, record: dict) -> None:
    """Append ``record`` to the Ledger, commit it on the branch and push."""
    paths = ledger.append(run.worktree, record, run.run_id)
    git.commit(run.worktree, paths, f"loop: ledger record {record['n']}")
    git.push(run.worktree, run.branch)


def run(world: World, limits: Limits, repo: Path | None = None) -> RunResult:
    """Run the loop from the clean ``main`` checkout at ``repo`` (default: here)."""
    repo = (repo or Path.cwd()).resolve()
    preflight(world, repo)
    this = _Run(repo, _run_id(world.now()))
    commit = git.rev(repo, MAIN)
    _say(f"run {this.run_id}: branch {this.branch} at {this.worktree}")
    git.add_worktree(repo, this.worktree, this.branch, commit)
    record = _baseline(world, this, limits, commit)
    _record(this, record)
    stop = StopReason.SUCCESS if record["profitable"] and record["safe"] else None
    return RunResult(this.run_id, this.branch, this.worktree, stop)
