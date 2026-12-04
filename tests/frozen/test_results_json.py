"""The ``results.json`` schema ``evaluate --seed S --out DIR`` writes.

The Agent is ``run_dir``'s untrained policy (see conftest.py).
"""

import json

from shadow_trader import cli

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
