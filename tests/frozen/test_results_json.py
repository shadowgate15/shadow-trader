"""The ``results.json`` schema ``evaluate --seed S --out DIR`` writes.

The Agent here is an untrained PPO policy built for whatever Observation the
environment has, so neither the Observation nor the PPO settings matter.
"""

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from stable_baselines3 import PPO

from shadow_trader import bars, cli, config, training

T0 = datetime(2016, 1, 4, tzinfo=UTC)
COUNT = 4000  # one Segment; the test Period is its last 600 Bars

SCORE = {
    "net_pips": float,
    "net_pct": float,
    "sharpe": float,
    "max_drawdown_pips": float,
    "max_drawdown_pct": float,
    "bars": int,
    "segments": int,
    "position_changes": int,
    "gross_pips": float,
    "spread_cost_pips": float,
}


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """Synthetic stored Bars and an untrained Agent saved where evaluate reads it."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    i = np.arange(COUNT)
    close = 1.1 + 2e-3 * np.sin(i / 37) + 4e-4 * np.sin(i / 5)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 1e-4
    low = np.minimum(open_, close) - 1e-4
    cols = {}
    for field, values in zip(bars.FIELDS, (open_, high, low, close), strict=True):
        cols[f"bid_{field}"] = list(values - 6e-5)
        cols[f"ask_{field}"] = list(values + 6e-5)
    times = [T0 + n * timedelta(minutes=5) for n in range(COUNT)]
    path = bars.bars_path()
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"time": times, **cols}, schema=bars.SCHEMA), path)
    market = training.load_market()
    env = market.make_env(market.structure.split.test)
    out = tmp_path / "runs" / "seed-7"
    out.mkdir(parents=True)
    PPO("MlpPolicy", env, device="cpu", seed=0).save(out / "ppo_eurusd.zip")
    return out


def strict(text: str):
    """Parse JSON, refusing NaN and Infinity."""

    def refuse(constant):
        raise ValueError(f"non-standard JSON constant {constant}")

    return json.loads(text, parse_constant=refuse)


def assert_score(s):
    assert set(s) == set(SCORE)
    for key, kind in SCORE.items():
        assert isinstance(s[key], kind) and not isinstance(s[key], bool), key


def test_evaluate_writes_results_json_with_exactly_the_schema(run_dir, capsys):
    cli.main(["evaluate", "--seed", "7", "--out", str(run_dir)])
    capsys.readouterr()
    r = strict((run_dir / "results.json").read_text())

    assert set(r) == {
        "seed",
        "checkpoint",
        "agent",
        "behaviour",
        "buy_and_hold",
        "random_baseline",
        "verdict",
    }
    assert r["seed"] == 7
    assert set(r["checkpoint"]) == {"kind", "timesteps"}
    assert r["checkpoint"]["kind"] in {"best", "final"}
    assert isinstance(r["checkpoint"]["timesteps"], int)
    assert_score(r["agent"])
    assert_score(r["buy_and_hold"])
    assert r["agent"]["segments"] == r["buy_and_hold"]["segments"] == 1

    b = r["behaviour"]
    assert set(b) == {
        "segments_after_day_one",
        "share_after_day_one",
        "median_time_in_position",
    }
    assert isinstance(b["segments_after_day_one"], int)
    assert all(
        v is None or isinstance(v, float)
        for v in (b["share_after_day_one"], b["median_time_in_position"])
    )

    rb = r["random_baseline"]
    assert set(rb) == {"seed", "draws", "mean", "beat_fraction"}
    assert (rb["seed"], rb["draws"]) == (42, 20)
    assert_score(rb["mean"])
    assert set(rb["beat_fraction"]) == {"net", "sharpe"}
    assert all(0.0 <= v <= 1.0 for v in rb["beat_fraction"].values())

    v = r["verdict"]
    assert set(v) == {"passed", "reasons"}
    assert isinstance(v["passed"], bool)
    assert all(isinstance(reason, str) for reason in v["reasons"])
    assert v["passed"] == (v["reasons"] == [])
