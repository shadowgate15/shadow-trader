"""The loop's command line: its flags and how it reports a stop or a failure."""

import pytest
from loop_world import PASSING, RUN_ID, SEEDS, FakeWorld, make_repo

from loop import Limits, cli


def test_the_flags_default_to_the_specs_limits():
    assert cli.limits([]) == Limits(
        max_iterations=30, max_rejections=5, seeds=SEEDS, jobs=5
    )


def test_every_limit_is_a_flag():
    argv = ["--max-iterations", "3", "--max-rejections", "2", "--jobs", "2"]
    assert cli.limits([*argv, "--seeds", "7", "8"]) == Limits(
        max_iterations=3, max_rejections=2, seeds=(7, 8), jobs=2
    )


def test_fewer_than_two_seeds_is_refused():
    with pytest.raises(SystemExit):
        cli.limits(["--seeds", "7"])


def test_a_failed_preflight_exits_2_with_its_reason(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(make_repo(tmp_path, monkeypatch))
    world = FakeWorld(scores={0: PASSING}, gh_ok=False)
    assert cli.main([], world) == 2
    assert "gh is not authenticated" in capsys.readouterr().err


def test_a_successful_baseline_exits_0_and_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(make_repo(tmp_path, monkeypatch))
    assert cli.main([], FakeWorld(scores={0: PASSING})) == 0
    assert f"run {RUN_ID} stopped: success" in capsys.readouterr().err


def test_resume_takes_a_run_id_and_fails_on_an_unknown_one(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(make_repo(tmp_path, monkeypatch))
    assert cli.main(["--resume", "20990101-000000"], FakeWorld(scores={})) == 2
    assert "cannot resume run 20990101-000000" in capsys.readouterr().err
