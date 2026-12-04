"""Seam B for loop iterations: ``loop.run`` with a scripted fake world, real git."""

import json

import pytest
from loop_world import (
    PASSING,
    RUN_ID,
    SEEDS,
    FakeWorld,
    Iter,
    Seed,
    git,
    issue_number,
    make_repo,
    proposal,
)

from loop import Limits, StopReason, run

LIMITS = Limits(max_iterations=30, max_rejections=5, seeds=SEEDS, jobs=5)
BRANCH = f"loop/{RUN_ID}"

LOSING_NETS = (-11600.0, -11500.0, -11400.0, -11550.0, -11450.0)
LOSING = {seed: Seed(net) for seed, net in zip(SEEDS, LOSING_NETS, strict=True)}


def shifted(by: float) -> dict[int, Seed]:
    """LOSING moved by ``by`` pips on every seed (same SE)."""
    return {seed: Seed(net + by) for seed, net in zip(SEEDS, LOSING_NETS, strict=True)}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    return make_repo(tmp_path, monkeypatch)


def worktree(repo):
    return repo / ".claude" / "worktrees" / f"loop-{RUN_ID}"


def ledger(repo):
    text = git(repo, "show", f"{BRANCH}:loop/ledger.jsonl")
    return [json.loads(line) for line in text.splitlines()]


def subjects(repo, since="main"):
    """The branch's commit subjects, oldest first, up to the final report."""
    *before, last = git(repo, "log", "--format=%s", f"{since}..{BRANCH}").splitlines()[
        ::-1
    ]
    assert last == "loop: final report"
    return before


def test_a_kept_change_that_is_profitable_and_safe_stops_with_success(repo):
    world = FakeWorld(scores={0: LOSING, 1: PASSING})
    result = run(world, LIMITS, repo=repo)
    assert result.stop is StopReason.SUCCESS
    base, it = ledger(repo)
    assert it["n"] == 1 and it["outcome"] == "kept" and it["reason"] is None
    assert it["issue"] == {
        "number": issue_number(1),
        "url": f"https://github.com/o/r/issues/{issue_number(1)}",
        "title": "Iteration 1: widen the Window",
    }
    assert it["lever"] == "Observation"
    assert it["incumbent_before"] == base["commit"]
    assert it["profitable"] and it["safe"]
    # the change stays on the branch, under its ledger commit
    assert subjects(repo) == [
        "loop: ledger record 0",
        "feat: iteration 1 change 0",
        "loop: ledger record 1",
    ]
    assert it["commit"] == git(repo, "rev-parse", f"{BRANCH}~2")
    assert git(repo, "rev-parse", f"origin/{BRANCH}") == git(repo, "rev-parse", BRANCH)


# One iteration, then the cap: what a single rejection leaves behind.
ONE = Limits(max_iterations=1, max_rejections=5, seeds=SEEDS, jobs=5)


def test_a_change_below_the_threshold_is_reset_away_and_kept_under_a_ref(repo):
    # LOSING has SE 35.36, so the threshold is 2 * sqrt(2) * 35.36 = 100.0
    world = FakeWorld(scores={0: LOSING, 1: shifted(99.0)})
    result = run(world, ONE, repo=repo)
    assert result.stop is StopReason.ITERATION_CAP
    _, it = ledger(repo)
    assert it["outcome"] == "rejected" and it["reason"] == "below_threshold"
    assert it["aggregate"]["delta"] == pytest.approx(99.0)
    assert it["aggregate"]["threshold"] == pytest.approx(100.0, abs=1e-3)
    # the branch holds only ledger commits; the ref holds the rejected change
    assert subjects(repo) == ["loop: ledger record 0", "loop: ledger record 1"]
    ref = f"refs/loop/{RUN_ID}/iter-1"
    assert git(repo, "rev-parse", ref) == it["commit"]
    assert git(repo, "log", "-1", "--format=%s", ref) == "feat: iteration 1 change 0"
    assert git(repo, "rev-parse", f"{ref}^") == git(repo, "rev-parse", f"{BRANCH}~2")
    assert git(repo, "ls-remote", "origin", "refs/loop/*") == ""
    assert git(worktree(repo), "status", "--porcelain") == ""
    [(number, comment, label)] = world.closed
    assert (number, label) == (issue_number(1), "loop-iteration")
    assert "rejected (`below_threshold`)" in comment
    assert f"refs/loop/{RUN_ID}/iter-1" in comment and it["commit"] in comment
    assert "| 44 | -11,301.0 |" in comment
    assert (
        "Mean -11,401.0 ± 35.4 SE; delta vs Incumbent 99.0; keep threshold 100.0"
        in comment
    )
    assert "- P1 FAIL:" in comment and "- S1 pass:" in comment


def test_a_change_just_above_the_threshold_is_kept(repo):
    world = FakeWorld(scores={0: LOSING, 1: shifted(101.0)})
    run(world, ONE, repo=repo)
    _, it = ledger(repo)
    assert it["outcome"] == "kept"
    assert subjects(repo)[1] == "feat: iteration 1 change 0"
    assert git(repo, "for-each-ref", "refs/loop") == ""
    [(_, comment, _)] = world.closed
    assert "**Loop verdict: kept.**" in comment
    assert f"kept on `{BRANCH}` at {it['commit']}" in comment


@pytest.mark.parametrize(
    ("script", "reason", "has_commit"),
    [
        (Iter(failing=frozenset({"tests", "ty"})), "tests", True),
        (Iter(failing=frozenset({"ruff", "ty"})), "ruff", True),
        (Iter(failing=frozenset({"ty"})), "ty", True),
        (Iter(train_error=True), "train_error", True),
        (Iter(diagnose="error_max_turns"), "session_error", False),
        (Iter(diagnose="timeout"), "timeout", False),
        (Iter(implement="error_max_budget_usd"), "session_error", True),
        (Iter(implement="timeout"), "timeout", True),
        (Iter(commits=0), "session_error", False),
        (Iter(dirty=True), "session_error", True),
    ],
)
def test_a_failed_iteration_is_reset_away_with_its_reason_code(
    repo, script, reason, has_commit
):
    world = FakeWorld(scores={0: LOSING, 1: PASSING}, iterations={1: script})
    result = run(world, ONE, repo=repo)
    assert result.stop is StopReason.ITERATION_CAP  # PASSING is never kept
    _, it = ledger(repo)
    assert (it["outcome"], it["reason"]) == ("failed", reason)
    assert it["detail"]
    assert subjects(repo) == ["loop: ledger record 0", "loop: ledger record 1"]
    assert git(worktree(repo), "status", "--porcelain") == ""
    refs = git(repo, "for-each-ref", "--format=%(refname) %(objectname)", "refs/loop")
    if has_commit:
        assert refs == f"refs/loop/{RUN_ID}/iter-1 {it['commit']}"
    else:
        assert refs == "" and it["commit"] is None
    md = git(repo, "show", f"{BRANCH}:loop/ledger.md")
    assert f"failed ({reason})" in md


def test_checks_run_in_order_and_stop_at_the_first_failure(repo):
    world = FakeWorld(
        scores={0: LOSING, 1: PASSING},
        iterations={1: Iter(failing=frozenset({"ruff"}))},
    )
    run(world, ONE, repo=repo)
    assert world.checks == [(1, "tests"), (1, "ruff")]
    assert not [s for s in world.scored if s[0] == 1]


def test_a_session_failure_skips_the_rest_but_records_its_cost(repo):
    world = FakeWorld(scores={0: LOSING}, iterations={1: Iter(implement="timeout")})
    run(world, ONE, repo=repo)
    _, it = ledger(repo)
    sessions = [(s["name"], s["subtype"], s["usd"], s["turns"]) for s in it["sessions"]]
    assert sessions == [
        ("diagnose", "success", 2.0, 30),
        ("implement", "timeout", 9.0, 120),
    ]
    assert {"diagnose", "implement"} <= set(it["wall_time"])
    assert world.checks == []
    [(number, comment, _)] = world.closed
    assert number == issue_number(1) and "failed (`timeout`)" in comment


def test_five_rejections_in_a_row_stop_the_loop_whatever_their_reasons(repo):
    world = FakeWorld(
        scores={0: LOSING, 1: shifted(500.0), 2: shifted(0.0), 6: shifted(10.0)},
        iterations={
            3: Iter(failing=frozenset({"tests"})),
            4: Iter(diagnose="timeout"),
            5: Iter(train_error=True),
        },
    )
    world.scores |= {4: LOSING, 5: LOSING}
    result = run(world, LIMITS, repo=repo)
    assert result.stop is StopReason.REJECTIONS
    records = ledger(repo)
    assert [(r["n"], r["outcome"]) for r in records] == [
        (0, "baseline"),
        (1, "kept"),
        (2, "rejected"),
        (3, "failed"),
        (4, "failed"),
        (5, "failed"),
        (6, "rejected"),
    ]
    # the keep moved the Incumbent: iteration 2 is judged against iteration 1
    assert records[2]["incumbent_before"] == records[1]["commit"]
    assert records[2]["aggregate"]["delta"] == pytest.approx(-500.0)
    assert len(world.closed) == 5  # iteration 4 filed no issue
    assert subjects(repo) == [
        "loop: ledger record 0",
        "feat: iteration 1 change 0",
        *(f"loop: ledger record {n}" for n in range(1, 7)),
    ]
    refs = git(repo, "for-each-ref", "--format=%(refname:short)", "refs/loop")
    assert refs.splitlines() == [f"loop/{RUN_ID}/iter-{n}" for n in (2, 3, 5, 6)]


def test_the_iteration_cap_stops_the_loop(repo):
    limits = Limits(max_iterations=3, max_rejections=5, seeds=SEEDS, jobs=5)
    scores = {0: LOSING, 1: shifted(200.0), 2: shifted(100.0), 3: shifted(400.0)}
    result = run(FakeWorld(scores=scores), limits, repo=repo)
    assert result.stop is StopReason.ITERATION_CAP
    assert [r["outcome"] for r in ledger(repo)] == [
        "baseline",
        "kept",
        "rejected",
        "kept",
    ]


def test_no_further_change_stops_the_loop_without_an_issue_or_implement(repo):
    world = FakeWorld(
        scores={0: LOSING},
        iterations={1: Iter(no_further_change="every Lever has been tried")},
    )
    result = run(world, LIMITS, repo=repo)
    assert result.stop is StopReason.NO_FURTHER_CHANGE
    _, it = ledger(repo)
    assert (it["outcome"], it["reason"]) == ("failed", "no_further_change")
    assert it["detail"] == "every Lever has been tried"
    assert it["issue"] is None and it["commit"] is None
    assert [s.name for _, s in world.sessions] == ["probe", "diagnose"]
    assert world.closed == []


@pytest.mark.parametrize(
    ("script", "problem"),
    [
        (Iter(title="Iteration 2: wrong number"), "title does not start"),
        (Iter(title="widen the Window"), "title does not start"),
        (Iter(body=proposal(skip="Hypothesis")), "Hypothesis"),
        (Iter(body=proposal(skip="Tests for `implement`")), "Tests for `implement`"),
        (Iter(issue_exists=False), "does not exist"),
    ],
)
def test_an_invalid_proposal_is_a_session_error_and_is_never_implemented(
    repo, script, problem
):
    world = FakeWorld(scores={0: LOSING}, iterations={1: script})
    run(world, ONE, repo=repo)
    _, it = ledger(repo)
    assert (it["outcome"], it["reason"]) == ("failed", "session_error")
    assert problem in it["detail"]
    assert [s.name for _, s in world.sessions] == ["probe", "diagnose"]
    if script.issue_exists:
        [(number, comment, label)] = world.closed
        assert number == issue_number(1) and label == "loop-iteration"
        assert problem in comment
    else:
        assert world.closed == [] and it["issue"] is None


def test_headings_match_at_any_level_without_backticks_or_case(repo):
    body = proposal().replace("## ", "### ").replace("`implement`", "Implement")
    world = FakeWorld(
        scores={0: LOSING, 1: shifted(500.0)}, iterations={1: Iter(body=body)}
    )
    run(world, ONE, repo=repo)
    assert ledger(repo)[1]["outcome"] == "kept"


def test_success_is_judged_on_the_incumbent_only(repo):
    # Iteration 1 is Profitable and Safe on its own seeds but not kept: its
    # mean beats the Incumbent's by less than the threshold.
    near = {seed: Seed(s.net + 100.0) for seed, s in PASSING.items()}
    limits = Limits(max_iterations=2, max_rejections=5, seeds=SEEDS, jobs=5)
    world = FakeWorld(scores={0: near | {46: Seed(-500.0)}, 1: PASSING, 2: PASSING})
    result = run(world, limits, repo=repo)
    base, one, two = ledger(repo)
    assert not (base["profitable"] and base["safe"])
    assert one["outcome"] == "rejected" and one["profitable"] and one["safe"]
    assert two["outcome"] == "rejected"
    assert result.stop is StopReason.ITERATION_CAP


def test_model_zips_stay_only_for_the_incumbent_and_the_latest_iteration(repo):
    limits = Limits(max_iterations=3, max_rejections=5, seeds=SEEDS, jobs=5)
    scores = {0: LOSING, 1: shifted(500.0), 2: shifted(0.0), 3: shifted(100.0)}
    run(FakeWorld(scores=scores), limits, repo=repo)
    data = repo.resolve() / "data" / "loop" / RUN_ID
    zips = sorted(p.relative_to(data).parts[0] for p in data.rglob("*.zip"))
    assert zips == ["iter-001"] * 10 + ["iter-003"] * 10
    assert not list(data.rglob("*.html"))
    assert len(list(data.rglob("results.json"))) == 20  # evidence is kept


def sessions_of(repo):
    world = FakeWorld(scores={0: LOSING, 1: shifted(500.0)})
    run(world, ONE, repo=repo)
    return {s.name: (cwd, s) for cwd, s in world.sessions}


def test_both_sessions_run_pinned_and_capped_in_the_loop_worktree(repo):
    s = sessions_of(repo)
    for name, turns, usd, minutes in (
        ("diagnose", 60, 5, 30),
        ("implement", 150, 15, 60),
    ):
        cwd, session = s[name]
        assert cwd == worktree(repo.resolve())
        assert session.model == "claude-opus-5-5"
        assert (session.max_turns, session.max_budget_usd) == (turns, usd)
        assert session.timeout_seconds == minutes * 60
    diagnose, implement = s["diagnose"][1], s["implement"][1]
    assert implement.prompt == f"/implement #{issue_number(1)}"
    assert implement.json_schema is None
    assert "loop/ledger.md" in diagnose.prompt
    assert '--title "Iteration 1: ' in diagnose.prompt
    assert '"## Tests for `implement`"' in diagnose.prompt
    props = diagnose.json_schema["properties"]
    assert set(props) == {"issue", "no_further_change", "reason"}


def test_diagnose_may_read_probe_in_scratch_and_file_one_issue_only(repo):
    _, d = sessions_of(repo)["diagnose"]
    for rule in (
        "Read",
        "Grep",
        "Glob",
        "Edit(./.loop-scratch/**)",
        "Write(./.loop-scratch/**)",
        "Bash(uv run python *)",
        "Bash(gh issue create *)",
    ):
        assert rule in d.allow
    assert "Edit" not in d.allow and "Write" not in d.allow
    for rule in (
        "Bash(git commit *)",
        "Bash(git push *)",
        "Bash(git checkout *)",
        "Bash(git reset *)",
        "Bash(git branch *)",
        "Bash(gh issue edit *)",
        "Bash(gh issue close *)",
        "Bash(gh issue comment *)",
        "Bash(gh pr *)",
        "Bash(uv run shadow-trader train *)",
        "Bash(uv run shadow-trader evaluate *)",
        "Bash(uv run shadow-trader fetch-data *)",
        "Bash(shadow-trader train *)",
    ):
        assert rule in d.deny


FROZEN = (
    "src/shadow_trader/bars.py",
    "src/shadow_trader/fetch.py",
    "src/shadow_trader/segments.py",
    "src/shadow_trader/evaluation.py",
    "src/shadow_trader/cli.py",
    "tests/frozen/**",
    "loop/**",
    "data/**",
)


def test_implement_may_build_and_commit_but_not_touch_frozen_paths_or_push(repo):
    _, i = sessions_of(repo)["implement"]
    for rule in (
        "Edit",
        "Write",
        "Skill",
        "Agent",
        "Bash(uv run pytest *)",
        "Bash(uv run ruff *)",
        "Bash(uv run ty *)",
        "Bash(git add *)",
        "Bash(git commit *)",
        "Bash(git diff *)",
        "Bash(git log *)",
        "Bash(git status *)",
        "Bash(gh issue view *)",
    ):
        assert rule in i.allow
    assert not [r for r in i.allow if r.startswith(("Bash(gh issue c", "Bash(uv add"))]
    for path in FROZEN:
        assert f"Edit(./{path})" in i.deny and f"Write(./{path})" in i.deny
    for rule in (
        "Bash(git push *)",
        "Bash(git checkout *)",
        "Bash(git reset *)",
        "Bash(git rebase *)",
        "Bash(git branch *)",
        "Bash(gh issue create *)",
        "Bash(gh issue close *)",
        "Bash(gh issue comment *)",
        "Bash(gh issue edit *)",
        "Bash(gh pr *)",
        "Bash(gh api *)",
        "Bash(uv add *)",
        "Bash(uv run shadow-trader train *)",
        "Bash(uv run shadow-trader evaluate *)",
        "Bash(uv run shadow-trader fetch-data *)",
    ):
        assert rule in i.deny


def ledger_md_at(repo, n):
    """``ledger.md`` as committed with record ``n``."""
    commit = git(
        repo, "log", "--format=%H", f"--grep=^loop: ledger record {n}$", BRANCH
    )
    return git(repo, "show", f"{commit}:loop/ledger.md")


def blocks(md):
    """The iterations with a full per-seed block, and each block's role."""
    return [
        (int(line.split()[2].rstrip(":")), line.rsplit("(", 1)[1].rstrip(")"))
        for line in md.splitlines()
        if line.startswith("### Iteration ")
    ]


def test_ledger_md_has_blocks_for_the_incumbent_and_the_last_3_iterations(repo):
    limits = Limits(max_iterations=5, max_rejections=5, seeds=SEEDS, jobs=5)
    scores = {0: LOSING, 1: shifted(500.0)} | {n: shifted(0.0) for n in range(2, 6)}
    run(FakeWorld(scores=scores), limits, repo=repo)
    # the Incumbent is iteration 1; the baseline is never a "recent" iteration
    assert blocks(ledger_md_at(repo, 1)) == [(1, "Incumbent")]
    assert blocks(ledger_md_at(repo, 2)) == [(1, "Incumbent"), (2, "recent")]
    assert blocks(ledger_md_at(repo, 5)) == [
        (1, "Incumbent"),
        (3, "recent"),
        (4, "recent"),
        (5, "recent"),
    ]
