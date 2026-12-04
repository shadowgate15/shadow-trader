import subprocess
import sys
from pathlib import Path

import pytest

from shadow_trader import cli

SUBCOMMANDS = ["fetch-data", "train", "evaluate"]
ENTRY_POINT = str(Path(sys.executable).parent / "shadow-trader")


def test_help_lists_exactly_the_three_subcommands():
    """Through the installed entry point, so the console script is pinned too."""
    result = subprocess.run(
        [ENTRY_POINT, "--help"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    listed = result.stdout.split("{")[1].split("}")[0].split(",")
    assert listed == SUBCOMMANDS


def parse(capsys, *args: str) -> tuple[int, str]:
    """``args`` through the CLI's parser: its exit code and what it printed."""
    try:
        cli.build_parser().parse_args(args)
        code = 0
    except SystemExit as exit:
        code = exit.code if isinstance(exit.code, int) else 1
    return code, capsys.readouterr().out


def flags(capsys, name: str) -> set[str]:
    """Every long option ``name --help`` lists, besides ``--help``."""
    code, help_text = parse(capsys, name, "--help")
    assert code == 0
    return {w.strip(",") for w in help_text.split() if w.startswith("--")} - {"--help"}


@pytest.mark.parametrize(
    "name,allowed",
    [
        ("fetch-data", set()),
        ("train", {"--seed", "--out"}),
        ("evaluate", {"--seed", "--out"}),
    ],
)
def test_only_train_and_evaluate_take_flags_and_only_seed_and_out(
    name, allowed, capsys
):
    assert flags(capsys, name) == allowed
    for flag in ("--timesteps", "--seed", "--out"):
        if flag not in allowed:
            assert parse(capsys, name, flag, "1")[0] != 0
