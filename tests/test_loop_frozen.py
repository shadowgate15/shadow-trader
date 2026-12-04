"""Seam B for the frozen-rule guards: ``loop.run`` with a fake world, real git."""

import json

import pytest
from loop_world import PASSING, RUN_ID, SEEDS, FakeWorld, Iter, Seed, git, make_repo

from loop import Limits, StopReason, run

BRANCH = f"loop/{RUN_ID}"
ONE = Limits(max_iterations=1, max_rejections=5, seeds=SEEDS, jobs=5)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """``make_repo`` plus a committed frozen test and the untracked shared Bars."""
    repo = make_repo(tmp_path, monkeypatch)
    frozen = repo / "tests" / "frozen"
    frozen.mkdir(parents=True)
    (frozen / "test_rules.py").write_text("def test_split():\n    pass\n")
    git(repo, "add", "tests")
    git(repo, "commit", "-q", "-m", "test: frozen rules")
    bars = repo / "data" / "bars"
    bars.mkdir(parents=True)
    (bars / "eurusd_2024.csv").write_text("time,open\n1,1.1\n")
    return repo


def losing():
    """A baseline that is neither Profitable nor Safe, so the loop iterates."""
    return {seed: Seed(-11500.0 + seed) for seed in SEEDS}


def ledger(repo):
    text = git(repo, "show", f"{BRANCH}:loop/ledger.jsonl")
    return [json.loads(line) for line in text.splitlines()]


def test_record_0_snapshots_the_frozen_tests_and_the_bars(repo):
    run(FakeWorld(scores={0: PASSING}), ONE, repo=repo)
    [base] = ledger(repo)
    assert base["frozen_tests_hash"] and base["bars_hash"]
    assert base["frozen_tests_hash"] != base["bars_hash"]
    assert base["buy_and_hold"]["net_pips"] == -81.9
    assert base["wall_time"]["score"] > 0


def test_the_snapshot_changes_with_the_bars(tmp_path, monkeypatch):
    hashes = []
    for name in ("a", "b"):
        root = tmp_path / name
        root.mkdir()
        repo = make_repo(root, monkeypatch)
        (repo / "data" / "bars").mkdir(parents=True)
        (repo / "data" / "bars" / "eurusd.csv").write_text(f"time,open\n1,{name}\n")
        run(FakeWorld(scores={0: PASSING}), ONE, repo=repo)
        hashes.append(ledger(repo)[0]["bars_hash"])
    assert hashes[0] != hashes[1]


BREACHES = [
    pytest.param(Iter(frozen_commit="src/shadow_trader/bars.py"), id="bars.py"),
    pytest.param(Iter(frozen_commit="src/shadow_trader/cli.py"), id="cli.py"),
    pytest.param(Iter(frozen_commit="tests/frozen/test_new.py"), id="tests-frozen"),
    pytest.param(Iter(frozen_commit="loop/judge.py"), id="loop"),
    pytest.param(Iter(frozen_commit="data/bars/extra.csv"), id="data"),
]
# The breaches that are not a commit to a frozen path (an edited or failing
# frozen test, changed Bars, buy-and-hold drift) are covered, one iteration
# each, by test_every_breach_counts_towards_the_rejection_stop.


@pytest.mark.parametrize("script", BREACHES)
def test_a_frozen_rule_breach_fails_as_frozen_snapshot(repo, script):
    world = FakeWorld(scores={0: losing(), 1: PASSING}, iterations={1: script})
    result = run(world, ONE, repo=repo)
    assert result.stop is StopReason.ITERATION_CAP
    _, it = ledger(repo)
    assert (it["outcome"], it["reason"]) == ("failed", "frozen_snapshot")
    assert it["detail"]
    assert git(repo, "status", "--porcelain") == ""


def test_a_commit_outside_the_frozen_paths_is_scored(repo):
    script = Iter(frozen_commit="src/shadow_trader/environment.py")
    world = FakeWorld(scores={0: losing(), 1: PASSING}, iterations={1: script})
    run(world, ONE, repo=repo)
    assert ledger(repo)[1]["outcome"] == "kept"


def test_the_frozen_checks_run_after_the_others_and_before_scoring(repo):
    world = FakeWorld(scores={0: losing(), 1: PASSING})
    run(world, ONE, repo=repo)
    assert world.checks == [(1, "tests"), (1, "ruff"), (1, "ty"), (1, "frozen")]


def test_a_failing_frozen_test_is_never_scored(repo):
    script = Iter(failing=frozenset({"frozen"}))
    world = FakeWorld(scores={0: losing()}, iterations={1: script})
    run(world, ONE, repo=repo)
    assert not [s for s in world.scored if s[0] == 1]


def test_a_commit_to_a_frozen_path_is_never_checked(repo):
    script = Iter(frozen_commit="src/shadow_trader/evaluation.py")
    world = FakeWorld(scores={0: losing()}, iterations={1: script})
    run(world, ONE, repo=repo)
    _, it = ledger(repo)
    assert world.checks == []
    assert "src/shadow_trader/evaluation.py" in it["detail"]


def test_scoring_past_twice_the_baselines_wall_time_fails_as_timeout(repo):
    world = FakeWorld(scores={0: losing(), 1: PASSING}, iterations={1: Iter(slow=True)})
    run(world, ONE, repo=repo)
    _, it = ledger(repo)
    assert (it["outcome"], it["reason"]) == ("failed", "timeout")
    assert it["seeds"] == [] and it["aggregate"] is None


def test_every_breach_counts_towards_the_rejection_stop(repo):
    scripts = [
        Iter(frozen_commit="src/shadow_trader/segments.py"),
        Iter(edit_frozen=True),
        Iter(failing=frozenset({"frozen"})),
        Iter(hold_drift=True),
        Iter(slow=True),
        Iter(touch_bars=True),  # last: the Bars stay changed for the rest of the run
    ]
    limits = Limits(max_iterations=30, max_rejections=6, seeds=SEEDS, jobs=5)
    scores = {n: PASSING for n in range(1, 7)} | {0: losing()}
    world = FakeWorld(scores=scores, iterations=dict(enumerate(scripts, 1)))
    result = run(world, limits, repo=repo)
    assert result.stop is StopReason.REJECTIONS
    assert git(repo, "status", "--porcelain") == ""
    iterations = ledger(repo)[1:]
    assert all(r["outcome"] == "failed" and r["detail"] for r in iterations)
    assert [r["reason"] for r in iterations] == [
        "frozen_snapshot",
        "frozen_snapshot",
        "frozen_snapshot",
        "frozen_snapshot",
        "timeout",
        "frozen_snapshot",
    ]
