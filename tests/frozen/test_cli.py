import subprocess
import sys
from pathlib import Path

import pytest

SUBCOMMANDS = ["fetch-data", "train", "evaluate"]
ENTRY_POINT = str(Path(sys.executable).parent / "shadow-trader")


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [ENTRY_POINT, *args], capture_output=True, text=True, check=False
    )


def test_help_lists_exactly_the_three_subcommands():
    result = run("--help")
    assert result.returncode == 0
    listed = result.stdout.split("{")[1].split("}")[0].split(",")
    assert listed == SUBCOMMANDS


def flags(name: str) -> set[str]:
    """Every long option ``name --help`` lists, besides ``--help``."""
    help_text = run(name, "--help").stdout
    return {w.strip(",") for w in help_text.split() if w.startswith("--")} - {"--help"}


@pytest.mark.parametrize(
    "name,allowed",
    [
        ("fetch-data", set()),
        ("train", {"--seed", "--out"}),
        ("evaluate", {"--seed", "--out"}),
    ],
)
def test_only_train_and_evaluate_take_flags_and_only_seed_and_out(name, allowed):
    assert flags(name) == allowed
    for flag in ("--timesteps", "--seed", "--out"):
        if flag not in allowed:
            assert run(name, flag, "1").returncode != 0
