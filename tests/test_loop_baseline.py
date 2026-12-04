"""Seam B for preflight and the baseline: ``loop.run`` with a fake world, real git."""

import json

import pytest
from loop_world import PASSING, RUN_ID, SEEDS, FakeWorld, Iter, Seed, git, make_repo

from loop import Limits, PreflightError, StopReason, run

# No iterations: these tests stop right after the baseline.
LIMITS = Limits(max_iterations=0, max_rejections=5, seeds=SEEDS, jobs=5)
BRANCH = f"loop/{RUN_ID}"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    return make_repo(tmp_path, monkeypatch)


def worktree(repo):
    return repo / ".claude" / "worktrees" / f"loop-{RUN_ID}"


def ledger(repo):
    lines = (worktree(repo) / "loop" / "ledger.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_a_baseline_that_is_profitable_and_safe_stops_with_success(repo):
    world = FakeWorld(scores={0: PASSING})
    result = run(world, LIMITS, repo=repo)
    assert result.stop is StopReason.SUCCESS
    assert result.run_id == RUN_ID
    [record] = ledger(repo)
    assert record["n"] == 0
    assert record["profitable"] and record["safe"]


LOSING_NETS = (-11600.0, -11500.0, -11400.0, -11550.0, -11450.0)
LOSING = {seed: Seed(net) for seed, net in zip(SEEDS, LOSING_NETS, strict=True)}


def test_a_failing_baseline_leaves_record_0_committed_and_pushed_on_the_branch(repo):
    main = git(repo, "rev-parse", "main")
    result = run(FakeWorld(scores={0: LOSING}), LIMITS, repo=repo)
    assert result.stop is StopReason.ITERATION_CAP
    assert result.branch == BRANCH
    # record 0, then the final report (#257)
    assert git(repo, "rev-parse", f"{BRANCH}~2") == main
    assert git(repo, "show", "--name-only", "--format=", f"{BRANCH}^").splitlines() == [
        "loop/ledger.jsonl",
        "loop/ledger.md",
    ]
    [line] = git(repo, "show", f"{BRANCH}:loop/ledger.jsonl").splitlines()
    record = json.loads(line)
    assert record["n"] == 0 and not record["profitable"]
    assert git(repo, "rev-parse", f"origin/{BRANCH}") == git(repo, "rev-parse", BRANCH)
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"


def test_a_baseline_whose_seeds_disagree_on_buy_and_hold_fails_without_a_record(
    repo,
):
    world = FakeWorld(scores={0: PASSING}, iterations={0: Iter(hold_drift=True)})
    with pytest.raises(PreflightError, match=r"buy-and-hold .* seeds \[45\]"):
        run(world, LIMITS, repo=repo)
    assert git(repo, "log", "--format=%s", f"main..{BRANCH}") == ""
    assert world.prs == []


def test_every_seed_is_scored_from_the_worktree_into_its_own_out(repo):
    world = FakeWorld(scores={0: PASSING})
    run(world, LIMITS, repo=repo)
    base = repo.resolve() / "data" / "loop" / RUN_ID / "iter-000"
    assert sorted((seed, wt, out) for _, seed, wt, out in world.scored) == [
        (seed, worktree(repo.resolve()), base / f"seed-{seed}") for seed in SEEDS
    ]


def test_record_0_holds_seeds_aggregate_criteria_buy_and_hold_and_wall_time(repo):
    world = FakeWorld(scores={0: PASSING})
    run(world, LIMITS, repo=repo)
    [r] = ledger(repo)
    assert r["commit"] == git(repo, "rev-parse", "main")
    assert r["outcome"] == "baseline" and r["reason"] is None
    assert r["seeds"][1] == {
        "seed": 43,
        "net_pips": 900.0,
        "sharpe": 0.02,
        "max_drawdown_pips": 400.0,
        "position_changes": 300,
        "gross_pips": 1050.0,
        "spread_cost_pips": 150.0,
        "segments_after_day_one": 30,
        "share_after_day_one": 0.75,
        "median_time_in_position": 12.0,
        "checkpoint_kind": "best",
        "checkpoint_timesteps": 40960,
        "validation_net_pips": 55.5,
    }
    # nets 1000, 900, 1100, 950, 1050: sample SD = sqrt(25000 / 4)
    a = r["aggregate"]
    assert a["mean"] == pytest.approx(1000.0)
    assert a["sd"] == pytest.approx(79.0569, abs=1e-4)
    assert a["se"] == pytest.approx(35.3553, abs=1e-4)
    assert a["net_positive_seeds"] == 5
    c = {k: (v["passed"], v["value"], v["threshold"]) for k, v in r["criteria"].items()}
    assert c["P1"] == (True, pytest.approx(1000.0), 0.0)
    assert c["P2"] == (True, pytest.approx(1081.9), pytest.approx(70.7107, abs=1e-4))
    assert c["P3"] == (True, pytest.approx(0.02), 0.0)
    assert c["P4"] == (True, 5, 4)
    assert c["S1"] == (True, 400.0, 900.0)
    assert c["S2"] == (True, 12.0, 6)
    assert c["S3"] == (True, pytest.approx(79.0569, abs=1e-4), pytest.approx(500.0))
    assert r["buy_and_hold"]["net_pips"] == -81.9
    assert r["buy_and_hold"]["max_drawdown_pips"] == 900.0
    assert r["wall_time"]["score"] == 1.0  # the fake clock ticks once per reading


@pytest.mark.parametrize(("hold", "safe"), [(6.0, True), (5.5, False), (None, False)])
def test_s2_needs_a_median_hold_of_at_least_6_bars_on_every_seed(repo, hold, safe):
    seeds = PASSING | {44: Seed(1100.0, median_hold=hold)}
    run(FakeWorld(scores={0: seeds}), LIMITS, repo=repo)
    [r] = ledger(repo)
    assert r["criteria"]["S2"]["passed"] is safe
    assert r["safe"] is safe


def test_profitable_fails_on_a_second_losing_seed_or_a_negative_mean_sharpe(repo):
    seeds = PASSING | {45: Seed(-10.0), 46: Seed(-20.0, sharpe=-0.2)}
    run(FakeWorld(scores={0: seeds}), LIMITS, repo=repo)
    [r] = ledger(repo)
    assert r["criteria"]["P4"]["passed"] is False
    assert r["criteria"]["P3"]["passed"] is False  # mean Sharpe (0.06 - 0.2) / 5
    assert r["profitable"] is False


def test_ledger_md_has_the_header_the_index_line_and_the_per_seed_block(repo):
    seeds = PASSING | {44: Seed(1100.0, median_hold=5.0)}
    run(FakeWorld(scores={0: seeds}), LIMITS, repo=repo)
    md = git(repo, "show", f"{BRANCH}:loop/ledger.md").splitlines()
    main = git(repo, "rev-parse", "--short=7", "main")
    assert md[0] == f"# Loop ledger: run {RUN_ID}"
    [inc] = [x for x in md if x.startswith("- **Incumbent:**")]
    assert f"iteration 0 (baseline) at `{main}`" in inc
    assert "test net 1,000.0 ± 35.4 pips (mean ± SE over 5 seeds)" in inc
    assert "Safe: no (failed: S2)" in inc
    # 2 * sqrt(2) * 35.3553 = 100.0
    assert any("about +100.0 pips" in x for x in md if x.startswith("- **Keep"))
    assert any(
        x.startswith("- **Buy-and-hold:** net -81.9 pips") and "900.0" in x for x in md
    )
    assert "| 0 | — | baseline | baseline | 1,000.0 ± 35.4 | — | S2 |" in md
    assert "### Iteration 0: baseline (Incumbent)" in md
    assert (
        "| 44 | 1,100.0 | 0.0200 | 400.0 | 300 | 1,250.0 | 150.0 | 30 | 75.0% "
        "| 5.0 | best @ 40,960 | 55.5 |"
    ) in md
    assert any(x.startswith("- S2 FAIL:") and "(5.0000 vs 6.0000)" in x for x in md)
    assert any(x.startswith("- P1 pass:") for x in md)


@pytest.mark.parametrize(
    ("dirty", "gh", "claude", "deny", "message"),
    [
        (True, True, True, True, "not clean"),
        (False, False, True, True, "gh is not authenticated"),
        (False, True, False, True, "claude is not on PATH"),
        (False, True, True, False, "a narrow deny rule did not override"),
    ],
)
def test_preflight_fails_fast_and_changes_nothing(
    repo, dirty, gh, claude, deny, message
):
    if dirty:
        (repo / "README.md").write_text("edited\n")
    world = FakeWorld(scores={0: PASSING}, gh_ok=gh, claude_ok=claude, deny_wins=deny)
    with pytest.raises(PreflightError, match=message):
        run(world, LIMITS, repo=repo)
    assert world.scored == []
    assert git(repo, "branch", "--list", "loop/*") == ""
    assert not (repo / ".claude").exists()


def test_the_preflight_probe_puts_a_narrow_deny_under_a_broad_allow(repo):
    world = FakeWorld(scores={0: PASSING})
    run(world, LIMITS, repo=repo)
    [(cwd, probe)] = world.sessions
    assert cwd == repo.resolve()
    assert probe.name == "probe"
    assert probe.allow == ("Bash(echo *)",)
    assert probe.deny == ("Bash(echo loop-deny-probe *)",)
    assert "echo loop-deny-probe" in probe.prompt
    assert probe.model == "claude-opus-5-5"
