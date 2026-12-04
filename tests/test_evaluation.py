from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from stable_baselines3 import PPO
from test_env import make_prices, spread_array
from test_training import TINY_PPO, stored_bars  # noqa: F401

from shadow_trader import cli, config, evaluation, training
from shadow_trader.env import (
    LOOKBACK,
    PIP,
    POSITIONS,
    TIME_IN_POSITION_SLOT,
    TradingEnv,
)

N = 24
LEAD = (
    LOOKBACK + 12
)  # leading history so no Segment is dropped for lack of Feature lookback


def test_metrics_net_return_in_pips_and_percent_of_notional():
    m = evaluation.compute_metrics([np.array([1.0, -3.0]), np.array([5.0])], 1.25)
    assert m.net_pips == pytest.approx(3.0)
    assert m.net_pct == pytest.approx(3 * PIP / 1.25 * 100)
    assert m.bars == 3
    assert m.segments == 2


def test_sharpe_is_per_bar_with_ddof_one_and_ignores_segment_seams():
    a, b = np.array([1.0, 2.0]), np.array([3.0, 6.0])
    m = evaluation.compute_metrics([a, b], 1.0)
    pips = np.array([1.0, 2.0, 3.0, 6.0])
    assert m.sharpe == pytest.approx(pips.mean() / pips.std(ddof=1))


@pytest.mark.parametrize("rewards", [[np.zeros(5)], [np.full(5, 0.3)], [np.zeros(1)]])
def test_zero_variance_sharpe_is_zero_not_nan(rewards):
    assert evaluation.compute_metrics(rewards, 1.0).sharpe == 0.0


def test_no_segments_gives_zeroed_metrics():
    m = evaluation.compute_metrics([], 1.0)
    assert (m.net_pips, m.sharpe, m.max_drawdown_pips, m.bars, m.segments) == (
        0.0,
        0.0,
        0.0,
        0,
        0,
    )


def test_drawdown_runs_from_a_zero_peak():
    losing = evaluation.compute_metrics([np.array([-2.0, -1.0])], 1.0)
    assert losing.max_drawdown_pips == pytest.approx(3.0)
    assert losing.max_drawdown_pct == pytest.approx(3 * PIP / 1.0 * 100)


def test_notional_is_the_first_scored_bar_mid_close_of_the_first_scored_segment():
    env = env_for([(0, 10), (50, 150), (160, 260)])  # first Segment is skipped
    s = evaluation.buy_and_hold(env)
    notional = env.mid[LEAD + 50 + N, 3]
    assert s.metrics.net_pct == pytest.approx(s.metrics.net_pips * PIP / notional * 100)


def test_equity_is_continuous_across_segments_for_drawdown():
    # +5 then segment two starts where one ended: peak 5, trough 5-4-3 = -2
    m = evaluation.compute_metrics([np.array([5.0]), np.array([-4.0, -3.0, 1.0])], 1.0)
    assert m.max_drawdown_pips == pytest.approx(7.0)


def always(action):
    return lambda obs: action


def env_for(segs, count=400, **kw):
    """Segments and indices are relative to the end of ``LEAD`` leading Bars."""
    shifted = [(first + LEAD, stop + LEAD) for first, stop in segs]
    return TradingEnv(make_prices(LEAD + count), shifted, **kw)


def spread_env(segs, spread_by_bar, count=400, **kw):
    """Like ``env_for`` with close Spread (pips) given per Bar (LEAD-relative)."""
    spread = spread_array(LEAD + count, {LEAD + b: p for b, p in spread_by_bar.items()})
    return env_for(segs, count, close_spread_pips=spread, **kw)


def test_segments_shorter_than_the_window_plus_a_step_are_skipped_entirely():
    env = env_for([(0, 10), (10, 10 + N), (50, 150), (160, 160 + N + 1)])
    s = evaluation.score(env, always(1))
    assert s.metrics.segments == 1
    assert s.metrics.bars == 100 - N - 1
    assert len(s.position_changes) == 1


def test_flat_policy_earns_nothing_and_never_changes_position():
    s = evaluation.score(env_for([(0, 100), (120, 220)]), always(1))
    assert s.metrics.net_pips == 0.0
    assert s.metrics.sharpe == 0.0
    assert s.position_changes == (0, 0)


def test_long_policy_is_flattened_at_each_segment_end_and_pays_spread_both_ways():
    env = env_for([(0, 100), (120, 220)])
    s = evaluation.score(env, always(2))
    p = env.mid[LEAD:, 3]
    gross = (p[99] - p[N]) + (p[219] - p[120 + N])
    assert s.metrics.net_pips == pytest.approx(gross / PIP - 4 * 0.5)
    assert s.position_changes == (2, 2)
    assert s.metrics.segments == 2


def test_final_flatten_pays_the_cost_of_the_segments_last_bar():
    env = spread_env([(0, 100)], {99: 6.0, 98: 20.0})
    s = evaluation.score(env, always(2))
    p = env.mid[LEAD:, 3]
    assert s.metrics.net_pips == pytest.approx((p[99] - p[N]) / PIP - 0.5 - 3.0)


def test_buy_and_hold_pays_the_per_bar_cost_at_open_and_close():
    env = spread_env([(0, 100), (120, 220)], {N: 4.0, 99: 8.0, 120 + N: 2.0})
    s = evaluation.buy_and_hold(env)
    p = env.mid[LEAD:, 3]
    gross = (p[99] - p[N]) + (p[219] - p[120 + N])
    # opens: 2.0 + 1.0; closes: 4.0 + 0.5 (floor at bar 219)
    assert s.metrics.net_pips == pytest.approx(gross / PIP - (2.0 + 4.0 + 1.0 + 0.5))


def test_random_baseline_pays_the_same_cost_function():
    segs = [(0, 200)]
    wide = spread_env(segs, {b: 4.0 for b in range(200)})
    floor_4 = env_for(segs, spread_pips=4.0)
    narrow = env_for(segs)
    a = evaluation.random_baseline(wide, (8,), draws=3)
    b = evaluation.random_baseline(floor_4, (8,), draws=3)
    c = evaluation.random_baseline(narrow, (8,), draws=3)
    assert [d.metrics for d in a] == [d.metrics for d in b]
    assert [d.metrics.net_pips for d in a] != [d.metrics.net_pips for d in c]


def test_bar_count_is_rewarded_bars_and_equity_has_no_cross_gap_return():
    env = env_for([(0, 100), (120, 220)])
    s = evaluation.score(env, always(2))
    assert s.metrics.bars == (99 - N) + (219 - 120 - N)


def test_reversal_counts_as_one_position_change():
    flip = iter([2, 0, 0, 1] + [1] * 500)
    s = evaluation.score(env_for([(0, 100)]), lambda obs: next(flip))
    assert s.position_changes == (3,)  # flat->long, long->short, short->flat


def test_cli_evaluate_prints_the_metrics_for_the_test_period(
    stored_bars,  # noqa: F811
    capsys,
):
    market = training.load_market()
    model = training.fit(market, total_timesteps=64, ppo=TINY_PPO).model
    path = training.model_path()
    path.parent.mkdir(parents=True)
    model.save(path)
    assert isinstance(PPO.load(path, device="cpu"), PPO)
    capsys.readouterr()
    cli.main(["evaluate"])
    out = capsys.readouterr().out
    for label in (
        "net (pips)",
        "% notional",
        "sharpe",
        "max DD (pips)",
        "max DD (%)",
        "Agent",
        "loading",
        "random Baseline: draw",
        "bars:",
        "segments:",
    ):
        assert label in out
    assert (
        "checkpoint: final @ 64 steps (ppo_eurusd_best.zip not found: "
        "no checkpoint had a Position change)"
    ) in out


# --- Baselines and verdict (#150) ---------------------------------------------


def held_changes(plan):
    return int(np.count_nonzero(np.diff([0.0, *(POSITIONS[a] for a in plan), 0.0])))


@pytest.mark.parametrize("changes", [0, 2, 3, 4, 7, 20])
def test_turnover_plan_reproduces_the_position_change_count_with_final_flatten(
    changes,
):
    for seed in range(25):
        rng = np.random.default_rng(seed)
        plan = evaluation.turnover_matched_plan(rng, 60, changes)
        assert len(plan) == 60
        assert held_changes(plan) == changes


def test_turnover_plan_for_zero_changes_stays_flat():
    plan = evaluation.turnover_matched_plan(np.random.default_rng(0), 30, 0)
    assert set(plan) == {1}


def test_buy_and_hold_is_long_from_each_segment_start_and_flat_at_the_end():
    env = env_for([(0, 100), (120, 220)])
    s = evaluation.buy_and_hold(env)
    p = env.mid[LEAD:, 3]
    gross = (p[99] - p[N]) + (p[219] - p[120 + N])
    assert s.position_changes == (2, 2)  # enter once, flatten once, per Segment
    assert s.metrics.net_pips == pytest.approx(gross / PIP - 4 * 0.5)


def test_random_baseline_matches_the_agent_turnover_per_segment_not_pooled():
    env = env_for([(0, 100), (120, 220), (240, 340)], count=400)
    agent = (0, 6, 2)
    draws = evaluation.random_baseline(env, agent)
    assert len(draws) == config.N_BASELINE_DRAWS == 20
    assert all(d.position_changes == agent for d in draws)


def test_random_baseline_is_reproducible_and_draws_differ():
    env = env_for([(0, 200)])
    a = evaluation.random_baseline(env, (8,))
    b = evaluation.random_baseline(env, (8,))
    assert [d.metrics for d in a] == [d.metrics for d in b]
    assert len({d.metrics.net_pips for d in a}) > 1


def test_random_baseline_skips_short_segments_like_score_does():
    env = env_for([(0, 10), (50, 150)])
    draws = evaluation.random_baseline(env, (4,))
    assert all(d.position_changes == (4,) for d in draws)


GOOD: dict[str, Any] = {
    "agent_net": 10.0,
    "agent_sharpe": 0.2,
    "hold_net": -5.0,
    "hold_sharpe": -0.1,
    "random_net": -8.0,
    "random_sharpe": -0.2,
    "agent_changes": 12,
}


def test_verdict_passes_when_strictly_greater_everywhere_and_trading():
    v = evaluation.verdict(**GOOD)
    assert v.passed
    assert v.reasons == ()


@pytest.mark.parametrize(
    "field", ["hold_net", "hold_sharpe", "random_net", "random_sharpe"]
)
def test_verdict_fails_on_a_tie_with_any_single_bar(field):
    args = {**GOOD, field: GOOD["agent_net" if "net" in field else "agent_sharpe"]}
    v = evaluation.verdict(**args)
    assert not v.passed
    assert len(v.reasons) == 1


@pytest.mark.parametrize(
    "field,value",
    [("hold_net", 11.0), ("hold_sharpe", 0.5), ("random_net", 99.0)],
)
def test_verdict_fails_when_a_baseline_is_ahead(field, value):
    assert not evaluation.verdict(**{**GOOD, field: value}).passed


def test_permanently_flat_agent_fails_even_when_it_outscores_both_baselines():
    flat = {**GOOD, "agent_net": 0.0, "agent_sharpe": 0.0, "agent_changes": 0}
    v = evaluation.verdict(**flat)
    assert not v.passed
    assert any("Position change" in r for r in v.reasons)


def test_cli_evaluate_prints_baselines_and_an_explicit_verdict(
    stored_bars,  # noqa: F811
    capsys,
):
    market = training.load_market()
    model = training.fit(market, total_timesteps=64, ppo=TINY_PPO).model
    path = training.model_path()
    path.parent.mkdir(parents=True)
    model.save(path)
    capsys.readouterr()
    cli.main(["evaluate"])
    out = capsys.readouterr().out
    assert "buy-and-hold" in out
    assert "random" in out
    assert "draws" in out
    assert "VERDICT: PASS" in out or "VERDICT: FAIL" in out
    assert "checkpoint: final @ 64 steps" in out


def test_cli_evaluate_prefers_the_best_model_and_reports_its_timestep(
    stored_bars,  # noqa: F811
    capsys,
):
    market = training.load_market()
    final = training.fit(market, total_timesteps=64, ppo=TINY_PPO).model
    best = training.fit(market, total_timesteps=128, ppo=TINY_PPO).model
    training.model_path().parent.mkdir(parents=True)
    final.save(training.model_path())
    best.save(training.best_model_path())
    capsys.readouterr()
    cli.main(["evaluate"])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert "checkpoint: best @ 128 steps (ppo_eurusd_best.zip)" in lines
    assert "checkpoint: final" not in out
    assert lines.index("checkpoint: best @ 128 steps (ppo_eurusd_best.zip)") < next(
        i for i, ln in enumerate(lines) if "net (pips)" in ln
    )


def test_gross_is_net_plus_the_spread_cost_paid():
    env = spread_env([(0, 100), (120, 220)], {N: 4.0, 99: 8.0, 120 + N: 2.0})
    s = evaluation.buy_and_hold(env)
    p = env.mid[LEAD:, 3]
    gross = ((p[99] - p[N]) + (p[219] - p[120 + N])) / PIP
    assert s.cost_pips == pytest.approx(2.0 + 4.0 + 1.0 + 0.5)
    assert s.gross_pips == pytest.approx(gross)


def test_a_flat_policy_pays_no_cost():
    s = evaluation.score(env_for([(0, 100)]), always(1))
    assert (s.cost_pips, s.gross_pips) == (0.0, 0.0)


def shaped(env):
    """``env`` with its Reward shaped away from the net P&L; info untouched."""
    step = env.step

    def shaped_step(action):
        obs, reward, terminated, truncated, info = step(action)
        return obs, 3.0 * reward + 100.0, terminated, truncated, info

    env.step = shaped_step
    return env


def test_a_reward_differing_from_net_pnl_leaves_the_score_and_trace_unchanged():
    plain = evaluation.score(busy(), busy_policy(), times=times_for(busy()))
    s = evaluation.score(shaped(busy()), busy_policy(), times=times_for(busy()))
    assert s.metrics == plain.metrics
    assert s.position_changes == plain.position_changes
    assert s.cost_pips == plain.cost_pips
    assert s.behaviour == plain.behaviour
    assert s.trace is not None
    assert s.trace.equals(plain.trace)
    assert plain.metrics.net_pips != 0.0  # a real, trading roll


# --- The per-Bar trace (#220) -------------------------------------------------

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def times_for(env):
    return tuple(T0 + i * timedelta(minutes=5) for i in range(len(env.mid)))


def traced(env, policy):
    return evaluation.score(env, policy, times=times_for(env))


def test_trace_has_one_row_per_bar_of_each_scored_segment_and_omits_the_rest():
    env = env_for([(0, 10), (50, 150), (160, 160 + N + 1), (200, 260)])
    trace = traced(env, always(1)).trace
    assert trace is not None
    assert trace.column("segment").to_pylist() == [1] * 100 + [3] * 60
    expected = [*range(LEAD + 50, LEAD + 150), *range(LEAD + 200, LEAD + 260)]
    assert trace.column("time").to_pylist() == [times_for(env)[b] for b in expected]
    for k, name in enumerate(("open", "high", "low", "close")):
        np.testing.assert_array_equal(
            trace.column(name).to_numpy(), env.mid[expected, k]
        )


def scripted(*plans):
    """A policy playing each plan in turn, one per scored Segment, then flat."""
    actions = iter([a for plan in plans for a in plan])
    return lambda obs: next(actions, 1)


# Segment 0: long, reversal to short, flat; Segment 1 ends long (the final flatten)
BUSY_SEGS = [(0, 60), (80, 140), (150, 160)]
BUSY_PLANS = ([1, 2, 2, 0, 0, 1] + [1] * 29, [1] * 30 + [0, 2, 2, 2, 2])


def busy_policy():
    return scripted(*BUSY_PLANS)


def busy():
    return spread_env(BUSY_SEGS, {b: 1.0 + b % 7 for b in range(400)})


def test_warm_up_and_last_rows_have_no_action_reward_or_time_in_position():
    trace = traced(busy(), busy_policy()).trace.to_pydict()
    for seg, start in ((0, 0), (1, 60)):
        rows = range(start, start + 60)
        warm, acts, last = rows[:N], rows[N:-1], rows[-1]
        assert all(trace["segment"][r] == seg for r in rows)
        assert [trace["action"][r] for r in warm] == [None] * N
        assert [trace["net_pnl"][r] for r in warm] == [None] * N
        assert [trace["time_in_position"][r] for r in warm] == [None] * N
        assert [trace["position"][r] for r in warm] == [0.0] * N
        assert None not in [trace["action"][r] for r in acts]
        assert None not in [trace["net_pnl"][r] for r in acts]
        assert None not in [trace["time_in_position"][r] for r in acts]
        assert trace["action"][last] is None
        assert trace["net_pnl"][last] is None
        assert trace["time_in_position"][last] is None  # no decision there
        assert trace["position"][last] == 0.0
    actions = ["flat", "long", "long", "short", "short", "flat"]
    assert trace["action"][N : N + 6] == actions
    assert trace["position"][N : N + 6] == [0.0, 1.0, 1.0, -1.0, -1.0, 0.0]


def test_trace_rewards_and_costs_reconcile_with_the_score():
    s = traced(busy(), busy_policy())
    rewards = s.trace.column("net_pnl").drop_null().to_numpy()
    assert rewards.sum() == pytest.approx(s.metrics.net_pips)
    assert sum(s.trace.column("cost_charged").to_pylist()) == pytest.approx(s.cost_pips)
    rows = s.trace.to_pydict()
    per_segment = [
        np.array(
            [
                r
                for r, seg in zip(rows["net_pnl"], rows["segment"], strict=True)
                if seg == i and r is not None
            ]
        )
        for i in (0, 1)
    ]
    notional = busy().mid[LEAD + N, 3]
    m = evaluation.compute_metrics(per_segment, notional)
    assert m.sharpe == pytest.approx(s.metrics.sharpe)
    assert m.max_drawdown_pips == pytest.approx(s.metrics.max_drawdown_pips)


def test_the_forced_final_flatten_lands_in_the_last_action_row():
    env = busy()
    trace = traced(env, busy_policy()).trace.to_pydict()
    last_action = 60 + 58  # Segment 1's last Action row, its Bar 58
    bar = LEAD + 80 + 58
    cost = env.cost_pips
    move = (env.mid[bar + 1, 3] - env.mid[bar, 3]) / PIP
    assert trace["position"][last_action] == 1.0
    assert trace["cost_charged"][last_action] == pytest.approx(cost[bar + 1] / 2)
    assert trace["net_pnl"][last_action] == pytest.approx(move - cost[bar + 1] / 2)
    # costs land only where the Position changes, at the decision Bar's cost
    position = [0.0, *trace["position"]]
    for r, charged in enumerate(trace["cost_charged"]):
        if r == last_action:
            continue
        change = abs(position[r + 1] - position[r]) if trace["action"][r] else 0.0
        assert charged == pytest.approx(change * trace["bar_spread_cost"][r] / 2)
    assert trace["cost_charged"][N + 3] == pytest.approx(cost[LEAD + N + 3])  # reversal


def test_trace_time_is_utc_and_parquet_round_trips_nulls_and_timestamps(tmp_path):
    trace = traced(busy(), busy_policy()).trace
    assert trace.schema.field("time").type == pa.timestamp("us", tz="UTC")
    assert all(t.utcoffset() == timedelta(0) for t in trace.column("time").to_pylist())
    path = tmp_path / "trace.parquet"
    evaluation.write_trace(trace, path)
    back = pq.read_table(path)
    assert back.schema == trace.schema
    assert back.equals(trace)
    assert back.column("action").null_count == 2 * (N + 1)
    assert back.column("net_pnl").null_count == 2 * (N + 1)
    assert back.column("time_in_position").null_count == 2 * (N + 1)


def test_score_without_times_records_no_trace():
    assert evaluation.score(busy(), busy_policy()).trace is None


def test_cli_evaluate_writes_the_trace_and_leaves_the_report_unchanged(
    stored_bars,  # noqa: F811
    capsys,
):
    market = training.load_market()
    model = training.fit(market, total_timesteps=64, ppo=TINY_PPO).model
    training.model_path().parent.mkdir(parents=True)
    model.save(training.model_path())
    capsys.readouterr()
    cli.main(["evaluate"])
    out = capsys.readouterr().out
    path = training.test_trace_path()
    assert path == config.DATA_DIR / "model" / "test_trace.parquet"
    trace = pq.read_table(path)
    env = market.make_env(market.structure.split.test)
    scored = sum(s - f for f, s in env.segments if s - f >= env.window_size + 2)
    assert trace.num_rows == scored
    assert trace.column("time").to_pylist()[0] == market.times[env.segments[0][0]]
    lines = out.splitlines()
    net = next(ln for ln in lines if ln.startswith(f"{'Agent':14}")).split()[1]
    assert float(net) == pytest.approx(
        trace.column("net_pnl").drop_null().to_numpy().sum(), abs=1e-4
    )
    assert "test_trace" not in out


def run_evaluate(capsys):
    market = training.load_market()
    model = training.fit(market, total_timesteps=64, ppo=TINY_PPO).model
    training.model_path().parent.mkdir(parents=True)
    model.save(training.model_path())
    capsys.readouterr()
    cli.main(["evaluate"])
    return capsys.readouterr().out


def test_cli_evaluate_writes_the_viewer_and_prints_its_path(
    stored_bars,  # noqa: F811
    capsys,
):
    out = run_evaluate(capsys)
    path = training.test_viewer_path()
    assert path == config.DATA_DIR / "model" / "test_viewer.html"
    assert path.exists() and path.stat().st_size > 0
    assert str(path) in out


def test_a_viewer_failure_warns_and_evaluate_still_writes_the_trace_and_report(
    stored_bars,  # noqa: F811
    monkeypatch,
    capsys,
):
    from shadow_trader import viewer

    def boom(*a, **k):
        raise RuntimeError("no template")

    monkeypatch.setattr(viewer, "write_viewer", boom)
    out = run_evaluate(capsys)  # cli.main must not raise
    assert "warning" in out.lower() and "no template" in out
    assert training.test_trace_path().exists()
    assert not training.test_viewer_path().exists()
    assert "VERDICT" in out


# --- Behavioural measures (a), (b), (c) (#234) -------------------------------

DAY = 288  # decision Bars in day one
LONG_SEG = (0, N + 1 + 400)  # 400 Actions: decision indices 0..399


def long_env(segments=1):
    segs = [(i * 500, i * 500 + LONG_SEG[1]) for i in range(segments)]
    return env_for(segs, count=500 * segments)


def stay_then(index, action, then=None):
    """Flat until decision ``index``, then ``action`` (and ``then`` after it)."""
    return [1] * index + [action] + ([] if then is None else [then] * 400)


@pytest.mark.parametrize("index,after", [(DAY - 1, False), (DAY, True)])
def test_a_change_counts_after_day_one_from_decision_index_288(index, after):
    s = evaluation.score(long_env(), scripted(stay_then(index, 2, 2)))
    assert s.behaviour.segments_after_day_one == (1 if after else 0)
    assert s.behaviour.share_after_day_one == (1.0 if after else 0.0)


def test_changes_only_inside_day_one_give_zero_segments_and_zero_share():
    plan = [2, 2, 0, 0, 1] + [1] * 395  # three decided changes, all in day one
    s = evaluation.score(long_env(2), scripted(plan, plan))
    assert s.behaviour.segments_after_day_one == 0
    assert s.behaviour.share_after_day_one == 0.0


def exit_at(k, side=2):
    """Enter ``side`` at decision 0, hold until Time in position reads ``k``, exit.

    Time in position is 0 at decision 1 (the Bar after entry), so the exit at
    decision ``k + 1`` sees ``k``.
    """
    return [side] * (k + 1) + [1]


@pytest.mark.parametrize("k", [0, 1, 6, 50])
def test_exiting_long_at_time_in_position_k_gives_a_median_of_k(k):
    s = evaluation.score(long_env(), scripted(exit_at(k) + [1] * 400))
    assert s.behaviour.median_time_in_position == k
    assert s.behaviour.share_after_day_one == 0.0  # entry and exit, both in day one


def test_a_reversal_counts_as_a_change_out_of_its_side():
    plan = [0, 0, 0, 2, 1] + [
        1
    ] * 395  # reversal out of short at 2; exit from long at 0
    s = evaluation.score(long_env(), scripted(plan))
    assert s.behaviour.median_time_in_position == 1.0  # median of 2 and 0


@pytest.mark.parametrize(
    "plans,median",
    [
        ((exit_at(3) + exit_at(5, 0), exit_at(10)), 5.0),  # odd: 3, 5, 10
        (
            (exit_at(3) + exit_at(5, 0), exit_at(10) + exit_at(20, 0)),
            7.5,
        ),  # even: 3, 5, 10, 20
    ],
)
def test_the_median_time_in_position_pools_changes_across_segments(plans, median):
    padded = [p + [1] * (400 - len(p)) for p in plans]
    s = evaluation.score(long_env(2), scripted(*padded))
    assert s.behaviour.median_time_in_position == median


def test_a_flat_policy_has_no_segments_after_day_one_and_empty_share_and_median():
    s = evaluation.score(long_env(2), always(1))
    assert s.behaviour.segments_after_day_one == 0
    assert s.behaviour.share_after_day_one is None
    assert s.behaviour.median_time_in_position is None


def test_buy_and_holds_final_flatten_is_not_a_decided_change():
    s = evaluation.buy_and_hold(long_env(2))
    assert s.behaviour.segments_after_day_one == 0
    assert (
        s.behaviour.share_after_day_one == 0.0
    )  # its one decided change: entry at index 0
    assert s.behaviour.median_time_in_position is None


def test_segments_after_day_one_counts_segments_not_changes():
    late = [1] * 300 + [2, 2, 0, 0, 1] + [1] * 95  # three changes after day one
    early = [2, 1] + [1] * 398  # two changes in day one
    s = evaluation.score(long_env(3), scripted(late, early, late))
    assert s.behaviour.segments_after_day_one == 2
    assert s.behaviour.share_after_day_one == pytest.approx(6 / 8)


def test_the_measures_are_identical_with_and_without_times():
    late = [1] * 300 + [2, 2, 0, 0, 1] + [1] * 95
    plans = (exit_at(3) + late[6:], exit_at(10) + exit_at(20, 0) + [1] * 300 + [2, 1])
    env = long_env(2)
    plain = evaluation.score(env, scripted(*plans))
    with_trace = traced(env, scripted(*plans))
    assert with_trace.trace is not None
    assert plain.behaviour == with_trace.behaviour
    assert (
        plain.behaviour.median_time_in_position is not None
        and plain.behaviour.share_after_day_one
    )


MEASURE_LABELS = (
    "Segments with a change after day one:",
    "share of changes after day one:",
    "median Time in position at changes out of long/short (Bars):",
)


def test_cli_evaluate_prints_the_behavioural_measures_and_the_existing_report(
    stored_bars,  # noqa: F811
    monkeypatch,
    capsys,
):
    real = evaluation.score
    measures = iter([(3, 0.25, 7.5)])

    def score(env, policy, *, times=None):
        s = real(env, policy, times=times)
        if times is None:  # the Baselines
            return s
        return replace(s, behaviour=evaluation.Behaviour(*next(measures)))

    monkeypatch.setattr(evaluation, "score", score)
    out = run_evaluate(capsys)
    lines = out.splitlines()
    block = [next(ln for ln in lines if label in ln) for label in MEASURE_LABELS]
    assert [ln.split(":")[-1].strip() for ln in block] == ["3", "25.0%", "7.5"]
    for label in ("net (pips)", "gross (pips)", "random Baseline:", "VERDICT"):
        assert label in out


def test_cli_evaluate_shows_empty_measures_as_a_dash(
    stored_bars,  # noqa: F811
    monkeypatch,
    capsys,
):
    real = evaluation.score

    def score(env, policy, *, times=None):
        s = real(env, policy, times=times)
        if times is None:
            return s
        return replace(s, behaviour=evaluation.Behaviour(0, None, None))

    monkeypatch.setattr(evaluation, "score", score)
    lines = run_evaluate(capsys).splitlines()
    block = [next(ln for ln in lines if label in ln) for label in MEASURE_LABELS]
    assert [ln.split(":")[-1].strip() for ln in block] == ["0", "\u2013", "\u2013"]


def test_trace_time_in_position_holds_raw_counts_beyond_one_day():
    env = long_env()
    trace = traced(env, always(2)).trace.to_pydict()
    held = [t for t in trace["time_in_position"] if t is not None]
    assert held == [0, *range(0, 399)]  # entry at 0, then 0..398 while long
    assert max(held) > DAY
    assert all(isinstance(t, int) for t in held)
    assert trace["time_in_position"][:N] == [None] * N
    assert trace["time_in_position"][-1] is None


def test_trace_keeps_raw_counts_above_one_day_while_the_agent_sees_the_cap():
    env = long_env()
    slots = []

    def long_and_watch(obs):
        slots.append(float(obs[TIME_IN_POSITION_SLOT]))
        return 2

    trace = traced(env, long_and_watch).trace.to_pydict()
    held = [t for t in trace["time_in_position"] if t is not None]
    assert len(held) == len(slots)
    beyond = [(raw, slot) for raw, slot in zip(held, slots, strict=True) if raw > DAY]
    assert [raw for raw, _ in beyond] == list(range(DAY + 1, 399))
    assert all(slot == 1.0 for _, slot in beyond)
    assert all(0.0 <= slot <= 1.0 for slot in slots)
