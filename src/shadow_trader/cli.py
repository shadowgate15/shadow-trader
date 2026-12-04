"""Command-line entry point.

No CLI flag overrides any configuration value. Flags name a run (its seed and
where it writes), never how the Agent is trained. ``train`` and ``evaluate``
take exactly ``--seed`` and ``--out``; ``fetch-data`` takes none.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from shadow_trader import bars, config, evaluation, fetch, training

SUBCOMMANDS = {
    "fetch-data": "Fetch and prepare the EUR/USD M5 history.",
    "train": "Train the PPO Agent.",
    "evaluate": "Evaluate the trained Agent against the baselines.",
}
# The subcommands that name a run with --seed and --out.
RUNS = {"train": training.run, "evaluate": evaluation.run}


def _fetch_data() -> None:
    result = fetch.run()
    bars.ingest(result.weeks, bars.bars_path())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shadow-trader")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in SUBCOMMANDS.items():
        cmd = sub.add_parser(name, help=text, description=text)
        if name in RUNS:
            cmd.add_argument(
                "--seed",
                type=int,
                default=config.SEED,
                help=f"the Agent's seed (default: {config.SEED})",
            )
            cmd.add_argument(
                "--out",
                type=Path,
                default=None,
                help="directory for every output, read back by evaluate "
                "(default: data/model)",
            )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command in RUNS:
        RUNS[args.command](seed=args.seed, out=args.out)
    else:
        _fetch_data()
