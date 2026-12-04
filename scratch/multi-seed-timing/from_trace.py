"""Throwaway: recompute evaluate's Agent numbers from test_trace.parquet alone."""
import json, sys
import numpy as np, pyarrow.parquet as pq
from shadow_trader import evaluation
from shadow_trader.evaluation import Decided

t = pq.read_table(sys.argv[1]).to_pandas() if False else pq.read_table(sys.argv[1]).to_pydict()
seg = np.array(t["segment"]); rew = t["reward"]; act = t["action"]
pos = np.array(t["position"]); cost = np.array(t["cost_charged"]); tip = t["time_in_position"]
rewards, changes, decided, notional = [], [], [], None
for s in dict.fromkeys(seg.tolist()):
    idx = np.flatnonzero(seg == s)
    a_rows = [i for i in idx if act[i] is not None]
    rs = np.array([rew[i] for i in a_rows]); rewards.append(rs)
    held = [0.0] + [pos[i] for i in a_rows] + [0.0]
    changes.append(int(np.count_nonzero(np.diff(held))))
    dec, prev = [], 0.0
    for k, i in enumerate(a_rows):
        if pos[i] != prev:
            dec.append(Decided(k, tip[i] if prev != 0.0 else None))
        prev = pos[i]
    decided.append(dec)
    if notional is None:
        notional = t["close"][a_rows[0]]
m = evaluation.compute_metrics(rewards, notional)
b = evaluation.behaviour(decided)
print(json.dumps({**m.__dict__, "position_changes": sum(changes),
    "cost_pips": float(cost.sum()), "gross_pips": m.net_pips + float(cost.sum()),
    **b.__dict__}, indent=1))
