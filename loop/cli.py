"""The loop's command line. Its flags tune a run's limits, never the Agent's
Configuration (that lives in ``shadow_trader.config``) and never the
Profitable and Safe thresholds (named constants in :mod:`loop.judge`)."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from loop.orchestration import (
    Limits,
    PreflightError,
    ScoringError,
    StopReason,
    run,
)
from loop.real_world import RealWorld
from loop.world import World

MAX_ITERATIONS = 30
MAX_REJECTIONS = 5
SEEDS = (42, 43, 44, 45, 46)
JOBS = 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m loop",
        description="Run the evaluate-change loop from a clean main checkout.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
        help=f"stop after this many iterations (default: {MAX_ITERATIONS})",
    )
    parser.add_argument(
        "--max-rejections",
        type=int,
        default=MAX_REJECTIONS,
        help=f"stop after this many rejections in a row (default: {MAX_REJECTIONS})",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(SEEDS),
        help="the seeds every configuration is scored on, at least two "
        f"(default: {' '.join(map(str, SEEDS))})",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=JOBS,
        help=f"seeds trained at once (default: {JOBS})",
    )
    parser.add_argument(
        "--resume",
        metavar="RUN_ID",
        help="continue the interrupted run RUN_ID from its last Ledger record",
    )
    return parser


def _args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(args.seeds) < 2:
        parser.error("--seeds needs at least two seeds to measure seed noise")
    return args


def limits(argv: Sequence[str] | None = None) -> Limits:
    args = _args(argv)
    return Limits(
        max_iterations=args.max_iterations,
        max_rejections=args.max_rejections,
        seeds=tuple(args.seeds),
        jobs=args.jobs,
    )


def main(argv: Sequence[str] | None = None, world: World | None = None) -> int:
    """Run the loop here; returns the exit code (2 when it failed)."""
    lim = limits(argv)
    repo = Path.cwd()
    try:
        resume_id = _args(argv).resume
        result = run(world or RealWorld(repo), lim, repo=repo, resume_id=resume_id)
    except (PreflightError, ScoringError) as e:
        print(f"loop: {e}", file=sys.stderr)
        return 2
    verdict = (
        ""
        if result.stop is StopReason.SUCCESS
        else "; not achievable under current scope"
    )
    print(
        f"run {result.run_id} stopped: {result.stop.value}{verdict} ({result.branch})",
        file=sys.stderr,
    )
    return 0
