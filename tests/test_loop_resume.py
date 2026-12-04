"""Seam B for ``--resume``: a run crashes part-way, then ``loop.run`` resumes it
with a fresh world over the same repo, issues and clock."""

import dataclasses
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest
from loop_world import (
    PASSING,
    RUN_ID,
    SEEDS,
    START,
    FakeWorld,
    Seed,
    git,
    issue_number,
    make_repo,
)

from loop import Limits, PreflightError, StopReason, run

BRANCH = f"loop/{RUN_ID}"
LOSING_NETS = (-11600.0, -11500.0, -11400.0, -11550.0, -11450.0)
LOSING = {seed: Seed(net) for seed, net in zip(SEEDS, LOSING_NETS, strict=True)}


def shifted(by: float) -> dict[int, Seed]:
    return {seed: Seed(net + by) for seed, net in zip(SEEDS, LOSING_NETS, strict=True)}


class Crash(Exception):
    """The process dying mid-run."""


@dataclass
class CrashingWorld(FakeWorld):
    """A FakeWorld that dies at ``crash``: ``("score", n)`` while scoring
    iteration n, ``("diagnose", n)`` as iteration n's diagnose starts, or
    ``("implement", n)`` just after iteration n's implement session."""

    crash: tuple[str, int] | None = None

    def score_seed(
        self, worktree: Path, seed: int, out: Path, deadline: datetime | None = None
    ) -> bool:
        n = int(out.parent.name.removeprefix("iter-"))
        if self.crash == ("score", n) and seed == 44:
            raise Crash
        return super().score_seed(worktree, seed, out, deadline)

    def run_session(self, cwd, session):
        if session.name == "diagnose" and self.crash == ("diagnose", self.n + 1):
            raise Crash
        result = super().run_session(cwd, session)
        if session.name == "implement" and self.crash == ("implement", self.n):
            raise Crash
        return result


def restarted(world: CrashingWorld, last: int) -> CrashingWorld:
    """A new process's world after a crash: GitHub's issues and the clock carry
    over; the script resumes after record ``last``."""
    return dataclasses.replace(
        world,
        crash=None,
        n=last,
        scored=[],
        sessions=[],
        checks=[],
        issues=dict(world.issues),
        closed=list(world.closed),
        prs=list(world.prs),
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    return make_repo(tmp_path, monkeypatch)


def worktree(repo):
    return repo / ".claude" / "worktrees" / f"loop-{RUN_ID}"


def ledger(repo):
    text = git(repo, "show", f"{BRANCH}:loop/ledger.jsonl")
    return [json.loads(line) for line in text.splitlines()]


def subjects(repo):
    """The branch's commit subjects, oldest first, up to the final report."""
    log = git(repo, "log", "--reverse", "--format=%s", f"main..{BRANCH}")
    *before, last = log.splitlines()
    assert last == "loop: final report"
    return before


def test_a_crash_after_implement_restarts_that_iteration_from_diagnose(repo):
    limits = Limits(max_iterations=2, max_rejections=2, seeds=SEEDS, jobs=5)
    scores = {0: LOSING, 1: shifted(10.0), 2: shifted(20.0)}
    world = CrashingWorld(scores=scores, crash=("implement", 2))
    with pytest.raises(Crash):
        run(world, limits, repo=repo)
    data = repo / "data" / "loop" / RUN_ID / "iter-002"
    (data / "stray.txt").write_text("from the abandoned attempt\n")
    # open look-alikes that are not this attempt's: someone else's, and one of
    # ours filed before record 1 (say by an earlier run)
    world.file_issue(900, "Iteration 2: by hand", author="someone-else")
    world.file_issue(901, "Iteration 2: an older run's", created=START)

    again = restarted(world, last=1)
    result = run(again, limits, repo=repo, resume_id=RUN_ID)

    # the abandoned attempt used no iteration and counted as no rejection: the
    # retried iteration 2 is the second rejection in a row
    assert result.stop is StopReason.REJECTIONS
    assert [r["n"] for r in ledger(repo)] == [0, 1, 2]
    assert [r["outcome"] for r in ledger(repo)] == ["baseline", "rejected", "rejected"]
    assert subjects(repo) == [f"loop: ledger record {n}" for n in range(3)]
    assert not (data / "stray.txt").exists()
    # the abandoned attempt's issue is closed as such, then 2 reruns from diagnose
    abandoned, retried = again.closed[1:]
    assert abandoned[0] == issue_number(2)
    assert "abandoned (interrupted)" in abandoned[1]
    assert abandoned[2] == "loop-iteration"
    assert "below_threshold" in retried[1]
    assert [s.name for _, s in again.sessions] == ["probe", "diagnose", "implement"]
    assert git(repo, "rev-parse", f"origin/{BRANCH}") == git(repo, "rev-parse", BRANCH)


def test_a_crash_before_record_0_reruns_the_baseline(repo):
    limits = Limits(max_iterations=30, max_rejections=5, seeds=SEEDS, jobs=5)
    world = CrashingWorld(scores={0: PASSING}, crash=("score", 0))
    with pytest.raises(Crash):
        run(world, limits, repo=repo)
    assert git(repo, "log", "--format=%s", f"main..{BRANCH}") == ""

    again = restarted(world, last=0)
    result = run(again, limits, repo=repo, resume_id=RUN_ID)

    assert result.stop is StopReason.SUCCESS
    [base] = ledger(repo)
    assert base["n"] == 0 and base["outcome"] == "baseline"
    assert base["commit"] == git(repo, "rev-parse", "main")
    assert sorted(seed for _, seed, _, _ in again.scored) == list(SEEDS)
    assert subjects(repo) == ["loop: ledger record 0"]
    assert again.closed == []


def test_a_crash_right_after_a_ledger_commit_starts_the_next_iteration(repo):
    limits = Limits(max_iterations=2, max_rejections=5, seeds=SEEDS, jobs=5)
    scores = {0: LOSING, 1: shifted(200.0), 2: PASSING}
    world = CrashingWorld(scores=scores, crash=("diagnose", 2))
    with pytest.raises(Crash):
        run(world, limits, repo=repo)
    # the crash came before record 1 was pushed
    git(repo, "push", "-q", "-f", "origin", f"{BRANCH}~2:refs/heads/{BRANCH}")

    again = restarted(world, last=1)
    result = run(again, limits, repo=repo, resume_id=RUN_ID)

    assert result.stop is StopReason.SUCCESS
    assert [(r["n"], r["outcome"]) for r in ledger(repo)] == [
        (0, "baseline"),
        (1, "kept"),
        (2, "kept"),
    ]
    # nothing was abandoned: the only issue closed is iteration 2's own
    assert [(n, "kept" in c) for n, c, _ in again.closed[1:]] == [
        (issue_number(2), True)
    ]
    assert git(repo, "rev-parse", f"origin/{BRANCH}") == git(repo, "rev-parse", BRANCH)


def test_resuming_a_run_that_does_not_exist_fails_preflight(repo):
    world = FakeWorld(scores={0: PASSING})
    with pytest.raises(PreflightError, match="no branch loop/20990101-000000"):
        run(world, Limits(30, 5, SEEDS, 5), repo=repo, resume_id="20990101-000000")


def test_a_resumed_run_already_at_a_stop_pushes_its_ledger_and_stops(repo):
    limits = Limits(max_iterations=2, max_rejections=5, seeds=SEEDS, jobs=5)
    world = CrashingWorld(scores={0: LOSING, 1: shifted(10.0)}, crash=("diagnose", 2))
    with pytest.raises(Crash):
        run(world, limits, repo=repo)
    git(repo, "push", "-q", "-f", "origin", f"{BRANCH}~1:refs/heads/{BRANCH}")

    again = restarted(world, last=1)
    one = dataclasses.replace(limits, max_iterations=1)
    result = run(again, one, repo=repo, resume_id=RUN_ID)

    assert result.stop is StopReason.ITERATION_CAP
    assert [s.name for _, s in again.sessions] == ["probe"]
    assert git(repo, "rev-parse", f"origin/{BRANCH}") == git(repo, "rev-parse", BRANCH)


def test_resuming_a_run_that_already_reported_changes_nothing_and_opens_no_pr(repo):
    limits = Limits(max_iterations=1, max_rejections=5, seeds=SEEDS, jobs=5)
    world = CrashingWorld(scores={0: LOSING, 1: shifted(10.0)})
    first = run(world, limits, repo=repo)
    tip = git(repo, "rev-parse", BRANCH)
    [pr] = world.prs

    again = restarted(world, last=1)
    result = run(again, limits, repo=repo, resume_id=RUN_ID)

    assert result.stop is first.stop is StopReason.ITERATION_CAP
    # the report commit stays, nothing new is committed, and no second PR opens
    assert git(repo, "rev-parse", BRANCH) == tip
    assert git(repo, "rev-parse", f"origin/{BRANCH}") == tip
    assert again.prs == [pr]
    assert [s.name for _, s in again.sessions] == ["probe"]
    assert again.closed == world.closed
