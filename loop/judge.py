"""Reading a scored seed and judging seeds: aggregates, Profitable and Safe.

The thresholds are named constants, never flags, so a run can't loosen its own
success bar. Every number is unshaped test net P&L from ``results.json``.
"""

import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

# Profitable: P2 needs the mean to beat buy-and-hold by more than this many SEs.
P2_SE_MULTIPLE = 2.0
# Profitable: P4 allows this many seeds with net <= 0.
P4_LOSING_SEEDS_ALLOWED = 1
# Safe: S2 needs every seed's median Time in position at exits to be at least this.
S2_MIN_MEDIAN_HOLD_BARS = 6
# Safe: S3 needs the SD of net across seeds to be at most this times |mean net|.
S3_MAX_SD_FRACTION = 0.5

PROFITABLE = ("P1", "P2", "P3", "P4")
SAFE = ("S1", "S2", "S3")


@dataclass(frozen=True)
class SeedResult:
    """One seed's test scores, as the ledger records them."""

    seed: int
    net_pips: float
    sharpe: float
    max_drawdown_pips: float
    position_changes: int
    gross_pips: float
    spread_cost_pips: float
    segments_after_day_one: int  # (a)
    share_after_day_one: float | None  # (b)
    median_time_in_position: float | None  # (c)
    checkpoint_kind: str
    checkpoint_timesteps: int
    validation_net_pips: float | None  # the selected Checkpoint's


def read_seed(out: Path) -> tuple[SeedResult, dict]:
    """The seed scored under ``out``, plus its buy-and-hold scores."""
    r = json.loads((out / "results.json").read_text())
    agent, b = r["agent"], r["behaviour"]
    seed = SeedResult(
        seed=r["seed"],
        net_pips=agent["net_pips"],
        sharpe=agent["sharpe"],
        max_drawdown_pips=agent["max_drawdown_pips"],
        position_changes=agent["position_changes"],
        gross_pips=agent["gross_pips"],
        spread_cost_pips=agent["spread_cost_pips"],
        segments_after_day_one=b["segments_after_day_one"],
        share_after_day_one=b["share_after_day_one"],
        median_time_in_position=b["median_time_in_position"],
        checkpoint_kind=r["checkpoint"]["kind"],
        checkpoint_timesteps=r["checkpoint"]["timesteps"],
        validation_net_pips=_selected_validation_net(out / "learning_curve.csv"),
    )
    return seed, r["buy_and_hold"]


def _selected_validation_net(path: Path) -> float | None:
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["selected"] == "True":
                return float(row["net_pips"])
    return None


@dataclass(frozen=True)
class Aggregate:
    mean: float
    sd: float  # sample SD over seeds
    se: float  # sd / sqrt(seeds)
    net_positive_seeds: int


def aggregate(seeds: list[SeedResult]) -> Aggregate:
    nets = [s.net_pips for s in seeds]
    sd = statistics.stdev(nets)
    return Aggregate(
        mean=statistics.fmean(nets),
        sd=sd,
        se=sd / math.sqrt(len(nets)),
        net_positive_seeds=sum(n > 0 for n in nets),
    )


@dataclass(frozen=True)
class Criterion:
    """One criterion's verdict: ``value`` compared with ``threshold``."""

    passed: bool
    value: float | None
    threshold: float
    rule: str


def criteria(
    seeds: list[SeedResult], agg: Aggregate, buy_and_hold: dict
) -> dict[str, Criterion]:
    """P1-P4 (Profitable) and S1-S3 (Safe) for ``seeds`` against buy-and-hold."""
    n = len(seeds)
    excess = agg.mean - buy_and_hold["net_pips"]
    p2_bar = P2_SE_MULTIPLE * agg.se
    sharpe = statistics.fmean(s.sharpe for s in seeds)
    min_positive = n - P4_LOSING_SEEDS_ALLOWED
    worst_dd = max(s.max_drawdown_pips for s in seeds)
    median_holds = [s.median_time_in_position for s in seeds]
    shortest = (
        None if None in median_holds else min(h for h in median_holds if h is not None)
    )
    sd_bar = S3_MAX_SD_FRACTION * abs(agg.mean)
    return {
        "P1": Criterion(agg.mean > 0, agg.mean, 0.0, "mean net > 0"),
        "P2": Criterion(
            excess > p2_bar,
            excess,
            p2_bar,
            f"mean net - buy-and-hold net > {P2_SE_MULTIPLE:g} SE",
        ),
        "P3": Criterion(sharpe > 0, sharpe, 0.0, "mean Sharpe > 0"),
        "P4": Criterion(
            agg.net_positive_seeds >= min_positive,
            agg.net_positive_seeds,
            min_positive,
            "net > 0 on all seeds but at most one",
        ),
        "S1": Criterion(
            worst_dd <= buy_and_hold["max_drawdown_pips"],
            worst_dd,
            buy_and_hold["max_drawdown_pips"],
            "max drawdown <= buy-and-hold's on every seed",
        ),
        "S2": Criterion(
            shortest is not None and shortest >= S2_MIN_MEDIAN_HOLD_BARS,
            shortest,
            S2_MIN_MEDIAN_HOLD_BARS,
            f"median Time in position at exits >= {S2_MIN_MEDIAN_HOLD_BARS} Bars "
            "on every seed",
        ),
        "S3": Criterion(
            agg.sd <= sd_bar,
            agg.sd,
            sd_bar,
            f"SD of net <= {S3_MAX_SD_FRACTION:g} |mean|",
        ),
    }
