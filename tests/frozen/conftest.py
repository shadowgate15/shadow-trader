"""Fixtures for the frozen tests. Self-contained: nothing here may import from
another test file, so a lever change elsewhere can't break a frozen rule."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from stable_baselines3 import PPO

from shadow_trader import bars, config, training

T0 = datetime(2016, 1, 4, tzinfo=UTC)
COUNT = 4000  # one Segment; the test Period is its last 600 Bars


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """Synthetic stored Bars, and an untrained Agent saved in a run's ``--out``.

    The Agent is an untrained PPO policy built for whatever Observation the
    environment has, so neither the Observation nor the PPO settings matter.
    """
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
