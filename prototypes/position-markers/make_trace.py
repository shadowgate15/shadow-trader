"""PROTOTYPE (throwaway, ticket #211): write the per-Bar trace of the real Agent.

Mirrors the shape settled in "Decide the per-Bar trace evaluate writes" (#210),
so the marker variants are judged against real Position changes. Not the real
implementation: it re-rolls the env by hand instead of changing `score()`.

    uv run python prototypes/position-markers/make_trace.py
writes prototypes/position-markers/trace.json (columnar, gitignored-ish: big).
"""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from stable_baselines3 import PPO

from shadow_trader import bars, config, training
from shadow_trader.env import POSITIONS

ACTIONS = ("short", "flat", "long")
OUT = Path(__file__).with_name("trace.json")

market = training.load_market()
times = pq.read_table(bars.bars_path(), columns=["time"]).column("time").to_pylist()
model = PPO.load(training.best_model_path(), device=config.DEVICE)
env = market.make_env(market.structure.split.test)
n = env.window_size

cols: dict[str, list] = {
    k: []
    for k in (
        "time",
        "segment",
        "open",
        "high",
        "low",
        "close",
        "action",
        "position",
        "reward",
        "cost_charged",
        "bar_spread_cost",
        "time_in_position",
    )
}


def row(t, seg, action, position, reward, cost, tip):
    cols["time"].append(int(times[t].timestamp()))
    cols["segment"].append(seg)
    for i, f in enumerate(("open", "high", "low", "close")):
        cols[f].append(round(float(market.mid[t, i]), 6))
    cols["action"].append(action)
    cols["position"].append(position)
    cols["reward"].append(None if reward is None else round(reward, 4))
    cols["cost_charged"].append(None if cost is None else round(cost, 4))
    cols["bar_spread_cost"].append(round(float(env.cost_pips[t]), 4))
    cols["time_in_position"].append(tip)


seg = -1
for i, (first, stop) in enumerate(env.segments):
    if stop - first < n + 2:
        continue
    seg += 1
    obs, _ = env.reset(options={"segment": i})
    for t in range(first, first + n):  # Warm-up
        row(t, seg, None, 0, None, None, None)
    truncated = False
    while not truncated:
        t, tip = env._bar, env._time_in_position
        a, _ = model.predict(obs, deterministic=True)
        a = int(a)
        obs, reward, _, truncated, info = env.step(a)
        row(t, seg, ACTIONS[a], int(POSITIONS[a]), reward, info["cost"], tip)
    flatten = env.flatten_cost()  # folded into the last Action row, as score() does
    cols["reward"][-1] = round(cols["reward"][-1] - flatten, 4)
    cols["cost_charged"][-1] = round(cols["cost_charged"][-1] + flatten, 4)
    row(env._bar, seg, None, 0, None, None, None)  # last Bar: no Action, flat

OUT.write_text(json.dumps(cols, separators=(",", ":")))
r = np.array([x for x in cols["reward"] if x is not None])
c = np.array([x for x in cols["cost_charged"] if x is not None])
print(f"rows {len(cols['time'])}, segments {seg + 1}, rewarded {len(r)}")
print(f"net {r.sum():.4f} pips, cost {c.sum():.4f} pips -> {OUT}")
