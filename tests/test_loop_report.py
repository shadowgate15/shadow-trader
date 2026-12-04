"""Seam B for the end of a run: ``loop/report.md`` and the one draft PR."""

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
)

from loop import Limits, StopReason, run

LIMITS = Limits(max_iterations=30, max_rejections=5, seeds=SEEDS, jobs=5)
BRANCH = f"loop/{RUN_ID}"

LOSING_NETS = (-11600.0, -11500.0, -11400.0, -11550.0, -11450.0)
LOSING = {seed: Seed(net) for seed, net in zip(SEEDS, LOSING_NETS, strict=True)}

SECTIONS = (
    "## Stop reason",
    "## Baseline vs final Incumbent",
    "## Profitable and Safe",
    "## Kept iterations",
    "## Rejections",
    "## Wall time and cost",
    "## Draft `evaluation-results.md` entry",
    "## The verdict is optimistic",
    "## Cleanup",
)


def shifted(by: float) -> dict[int, Seed]:
    return {seed: Seed(net + by) for seed, net in zip(SEEDS, LOSING_NETS, strict=True)}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    return make_repo(tmp_path, monkeypatch)


def report(repo) -> str:
    return git(repo, "show", f"{BRANCH}:loop/report.md")


SCENARIOS = {
    StopReason.SUCCESS: (
        FakeWorld(scores={0: LOSING, 1: PASSING}),
        LIMITS,
    ),
    StopReason.REJECTIONS: (
        FakeWorld(
            scores={0: LOSING, 1: LOSING},
            iterations={2: Iter(failing=frozenset({"ty"}))},
        ),
        Limits(max_iterations=30, max_rejections=2, seeds=SEEDS, jobs=5),
    ),
    StopReason.ITERATION_CAP: (
        FakeWorld(scores={0: LOSING, 1: shifted(500.0)}),
        Limits(max_iterations=1, max_rejections=5, seeds=SEEDS, jobs=5),
    ),
    StopReason.NO_FURTHER_CHANGE: (
        FakeWorld(scores={0: LOSING}, iterations={1: Iter(no_further_change="done")}),
        LIMITS,
    ),
}


@pytest.mark.parametrize("stop", list(SCENARIOS))
def test_every_stop_writes_a_full_report_and_opens_one_draft_pr(repo, stop):
    world, limits = SCENARIOS[stop]
    result = run(world, limits, repo=repo)
    assert result.stop is stop
    text = report(repo)
    for section in SECTIONS:
        assert section in text, section
    verdict = "not achievable under current scope"
    assert (verdict in text) is (stop is not StopReason.SUCCESS)
    assert f"`{stop.value}`" in text
    # the report is the branch's last commit, pushed
    assert git(repo, "log", "-1", "--format=%s", BRANCH) == "loop: final report"
    assert git(repo, "rev-parse", f"origin/{BRANCH}") == git(repo, "rev-parse", BRANCH)
    [(branch, title, body)] = world.prs
    assert branch == BRANCH and RUN_ID in title and stop.value in title
    assert body.strip() == text  # git() strips the trailing newline


def test_the_report_gives_seeds_criteria_kept_rejections_cost_and_cleanup(repo):
    world = FakeWorld(
        scores={0: LOSING, 1: shifted(500.0), 2: shifted(450.0), 4: PASSING},
        iterations={3: Iter(failing=frozenset({"tests"}))},
    )
    run(world, LIMITS, repo=repo)
    text = report(repo)
    kept_one = git(repo, "rev-parse", f"{BRANCH}~6")  # iteration 1's change
    url = f"https://github.com/o/r/issues/{issue_number(1)}"
    # kept iterations, linked to their issue and commit
    assert f"[#{issue_number(1)} Iteration 1: widen the Window]({url})" in text
    assert f"[`{kept_one[:7]}`](https://github.com/o/r/commit/{kept_one})" in text
    # rejections grouped by reason code
    assert "| `below_threshold` | 1 | 2 |" in text
    assert "| `tests` | 1 | 3 |" in text
    # per-seed baseline vs final: seed 42 went from -11,600.0 to 1,000.0
    assert "| 42 | -11,600.0 | 1,000.0 |" in text
    assert "| Mean ± SE | -11,500.0 ± 35.4 | 1,000.0 ± 35.4 |" in text
    # the final Incumbent's criteria
    assert "| P1 | mean net > 0 | 1,000.0000 | 0.0000 | pass |" in text
    assert "| S3 | SD of net <= 0.5 \\|mean\\| | 79.0569 | 500.0000 | pass |" in text
    # every session's USD: 4 diagnose at 2.0 plus 4 implement at 9.0
    assert "$44.00" in text
    assert "5-seed mean ± SE" in text and "1,000.0 ± 35.4" in text
    assert "limitation 12" in text
    assert (
        f"git for-each-ref --format='%(refname)' refs/loop/{RUN_ID}/ "
        "| xargs -n 1 git update-ref -d" in text
    )
    assert f"rm -rf data/loop/{RUN_ID}/" in text
