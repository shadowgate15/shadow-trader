"""Scoring, the Spread cost rule, the Baselines and the verdict.

Every roll here goes through the scoring module's public functions with
policies that never read the Observation, on a deterministic synthetic market,
so a change to the Observation, the Features or the Reward cannot fail them.
"""

import itertools
import math
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from shadow_trader import bars, config, evaluation
from shadow_trader.env import TradingEnv

PIP = 1e-4
N = 24  # the Window size these environments are built with
LEAD = 2000  # leading Bars: Feature lookback, so no Segment is dropped
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def prices(count: int) -> np.ndarray:
    """Deterministic Mid OHLC (open, high, low, close), Open == previous Close."""
    i = np.arange(count)
    close = 1.1 + 2e-3 * np.sin(i / 37) + 4e-4 * np.sin(i / 5) + 1e-4 * np.cos(i / 2)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 5e-5
    low = np.minimum(open_, close) - 5e-5
    return np.column_stack([open_, high, low, close])


def env_for(segs, count=400, spread_by_bar=None, floor=config.SPREAD_PIPS):
    """Segments and Bar indices are relative to the end of ``LEAD`` leading Bars.

    ``spread_by_bar`` gives the close Spread (pips) of chosen Bars, zero elsewhere.
    """
    spread = np.zeros(LEAD + count)
    for bar, pips in (spread_by_bar or {}).items():
        spread[LEAD + bar] = pips
    return TradingEnv(
        prices(LEAD + count),
        [(first + LEAD, stop + LEAD) for first, stop in segs],
        window_size=N,
        spread_pips=floor,
        close_spread_pips=spread,
    )


def close(env, bar):
    """Mid close of LEAD-relative ``bar``."""
    return env.mid[LEAD + bar, 3]


def always(action):
    return lambda obs: action


def scripted(*plans):
    """A policy playing each plan in turn, one per scored Segment, then flat."""
    actions = iter([a for plan in plans for a in plan])
    return lambda obs: next(actions, 1)


# --- Metrics ------------------------------------------------------------------


def test_net_return_is_in_pips_and_percent_of_notional():
    m = evaluation.compute_metrics([np.array([1.0, -3.0]), np.array([5.0])], 1.25)
    assert m.net_pips == pytest.approx(3.0)
    assert m.net_pct == pytest.approx(3 * PIP / 1.25 * 100)
    assert (m.bars, m.segments) == (3, 2)


def test_sharpe_is_per_bar_with_ddof_one_across_segments():
    m = evaluation.compute_metrics([np.array([1.0, 2.0]), np.array([3.0, 6.0])], 1.0)
    # mean 3, sample variance (4 + 1 + 0 + 9) / 3 = 14/3
    assert m.sharpe == pytest.approx(3.0 / math.sqrt(14 / 3))


@pytest.mark.parametrize("pnl", [[np.zeros(5)], [np.full(5, 0.3)], [np.zeros(1)]])
def test_zero_variance_sharpe_is_zero_not_nan(pnl):
    assert evaluation.compute_metrics(pnl, 1.0).sharpe == 0.0


def test_no_segments_give_zeroed_metrics():
    m = evaluation.compute_metrics([], 1.0)
    assert (m.net_pips, m.sharpe, m.max_drawdown_pips, m.bars, m.segments) == (
        0.0,
        0.0,
        0.0,
        0,
        0,
    )


def test_drawdown_runs_from_a_zero_peak():
    m = evaluation.compute_metrics([np.array([-2.0, -1.0])], 1.0)
    assert m.max_drawdown_pips == pytest.approx(3.0)
    assert m.max_drawdown_pct == pytest.approx(3 * PIP * 100)


def test_equity_is_continuous_across_segments_for_drawdown():
    # +5, then Segment two starts at 5: trough 5 - 4 - 3 = -2, so 7 down
    m = evaluation.compute_metrics([np.array([5.0]), np.array([-4.0, -3.0, 1.0])], 1.0)
    assert m.max_drawdown_pips == pytest.approx(7.0)


# --- Scoring a roll -----------------------------------------------------------


def test_segments_shorter_than_the_window_plus_a_step_are_skipped_entirely():
    env = env_for([(0, 10), (10, 10 + N), (50, 150), (160, 160 + N + 1)])
    s = evaluation.score(env, always(1))
    assert s.metrics.segments == 1
    assert s.metrics.bars == 100 - N - 1
    assert len(s.position_changes) == 1


def test_a_flat_policy_earns_nothing_pays_nothing_and_never_changes_position():
    s = evaluation.score(env_for([(0, 100), (120, 220)]), always(1))
    assert (s.metrics.net_pips, s.metrics.sharpe) == (0.0, 0.0)
    assert (s.cost_pips, s.gross_pips) == (0.0, 0.0)
    assert s.position_changes == (0, 0)


def test_long_is_flattened_at_each_segment_end_and_pays_the_floor_both_ways():
    env = env_for([(0, 100), (120, 220)])
    s = evaluation.score(env, always(2))
    gross = (close(env, 99) - close(env, N)) + (close(env, 219) - close(env, 120 + N))
    assert s.metrics.net_pips == pytest.approx(gross / PIP - 4 * 0.5)
    assert s.position_changes == (2, 2)
    assert s.metrics.bars == (99 - N) + (219 - 120 - N)  # no cross-Gap return


def test_the_final_flatten_pays_the_cost_of_the_segments_last_bar():
    env = env_for([(0, 100)], spread_by_bar={99: 6.0, 98: 20.0})
    s = evaluation.score(env, always(2))
    move = (close(env, 99) - close(env, N)) / PIP
    assert s.metrics.net_pips == pytest.approx(move - 0.5 - 3.0)


def test_a_reversal_counts_as_one_position_change():
    s = evaluation.score(env_for([(0, 100)]), scripted([2, 0, 0, 1]))
    assert s.position_changes == (3,)  # flat->long, long->short, short->flat


def test_notional_is_the_first_scored_bars_mid_close():
    env = env_for([(0, 10), (50, 150), (160, 260)])  # the first is skipped
    s = evaluation.score(env, always(0))
    notional = close(env, 50 + N)
    assert s.metrics.net_pct == pytest.approx(s.metrics.net_pips * PIP / notional * 100)


def shaped(env):
    """``env`` with its Reward shaped away from the net P&L; info untouched."""
    step = env.step

    def shaped_step(action):
        obs, reward, terminated, truncated, info = step(action)
        return obs, 3.0 * reward + 100.0, terminated, truncated, info

    env.step = shaped_step
    return env


def test_scoring_ignores_the_reward():
    plans = ([1, 2, 2, 0, 0, 1] + [1] * 29, [1] * 30 + [0, 2, 2, 2, 2])

    def busy():
        return env_for(
            [(0, 60), (80, 140), (150, 160)],
            spread_by_bar={b: 1.0 + b % 7 for b in range(400)},
        )

    times = [T0 + i * timedelta(minutes=5) for i in range(LEAD + 400)]
    plain = evaluation.score(busy(), scripted(*plans), times=times)
    s = evaluation.score(shaped(busy()), scripted(*plans), times=times)
    assert plain.metrics.net_pips != 0.0  # a real, trading roll
    assert s.metrics == plain.metrics
    assert s.position_changes == plain.position_changes
    assert s.cost_pips == plain.cost_pips
    assert s.behaviour == plain.behaviour
    assert s.trace is not None and plain.trace is not None
    assert s.trace.equals(plain.trace)


# --- The Spread cost rule -----------------------------------------------------


@pytest.mark.parametrize(
    "spread,cost",
    [(0.0, 1.0), (0.4, 1.0), (-3.0, 1.0), (1.0, 1.0), (2.5, 2.5), (9.0, 9.0)],
)
def test_a_change_pays_half_the_floored_close_spread_of_its_decision_bar(spread, cost):
    env = env_for([(0, 100)], spread_by_bar={N: spread, N + 1: 50.0})
    s = evaluation.score(env, scripted([2] + [1] * 100))  # long one Bar, then flat
    move = (close(env, N + 1) - close(env, N)) / PIP
    # opened at Bar N (its Spread), closed at Bar N + 1 (50 pips wide)
    assert s.cost_pips == pytest.approx(cost / 2 + 50.0 / 2)
    assert s.metrics.net_pips == pytest.approx(move - cost / 2 - 25.0)


def test_buy_and_hold_pays_each_bars_cost_at_open_and_close_and_gross_adds_it_back():
    env = env_for([(0, 100), (120, 220)], spread_by_bar={N: 4.0, 99: 8.0, 120 + N: 2.0})
    s = evaluation.buy_and_hold(env)
    gross = (close(env, 99) - close(env, N)) + (close(env, 219) - close(env, 120 + N))
    # opens: 4.0/2 + 2.0/2; closes: 8.0/2 + 1.0/2 (the floor at Bar 219)
    assert s.cost_pips == pytest.approx(2.0 + 1.0 + 4.0 + 0.5)
    assert s.gross_pips == pytest.approx(gross / PIP)
    assert s.metrics.net_pips == pytest.approx(gross / PIP - 7.5)


def test_the_close_spread_is_ask_close_minus_bid_close_in_pips():
    table = pa.table(
        {"bid_close": [1.1000, 1.2000, 1.3000], "ask_close": [1.1008, 1.1998, 1.3]}
    )
    np.testing.assert_allclose(bars.close_spread_pips(table), [8.0, -2.0, 0.0])


# --- Baselines ----------------------------------------------------------------


def held_changes(plan):
    positions = [0, *(a - 1 for a in plan), 0]
    return sum(a != b for a, b in itertools.pairwise(positions))


@pytest.mark.parametrize("changes", [0, 2, 3, 4, 7, 20])
def test_turnover_plan_has_exactly_the_changes_with_the_final_flatten(changes):
    for seed in range(25):
        plan = evaluation.turnover_matched_plan(
            np.random.default_rng(seed), 60, changes
        )
        assert len(plan) == 60
        assert held_changes(plan) == changes


def test_turnover_plan_for_zero_changes_stays_flat():
    plan = evaluation.turnover_matched_plan(np.random.default_rng(0), 30, 0)
    assert set(plan) == {1}


def test_buy_and_hold_is_long_from_each_segment_start_and_flat_at_the_end():
    env = env_for([(0, 100), (120, 220)])
    s = evaluation.buy_and_hold(env)
    gross = (close(env, 99) - close(env, N)) + (close(env, 219) - close(env, 120 + N))
    assert s.position_changes == (2, 2)
    assert s.metrics.net_pips == pytest.approx(gross / PIP - 4 * 0.5)


def test_random_baseline_matches_turnover_per_segment_with_twenty_draws():
    env = env_for([(0, 10), (50, 150), (160, 260), (280, 380)])  # first skipped
    agent = (0, 6, 2)
    draws = evaluation.random_baseline(env, agent)
    assert len(draws) == 20
    assert all(d.position_changes == agent for d in draws)


def test_random_baseline_is_reproducible_and_its_draws_differ():
    env = env_for([(0, 200)])
    a = evaluation.random_baseline(env, (8,))
    b = evaluation.random_baseline(env, (8,))
    assert [d.metrics for d in a] == [d.metrics for d in b]
    assert len({d.metrics.net_pips for d in a}) > 1


def test_random_baseline_pays_the_same_cost_function():
    segs = [(0, 200)]
    wide = env_for(segs, spread_by_bar={b: 4.0 for b in range(200)})
    floor_4 = env_for(segs, floor=4.0)
    narrow = env_for(segs)
    a, b, c = (
        evaluation.random_baseline(e, (8,), draws=3) for e in (wide, floor_4, narrow)
    )
    assert [d.metrics for d in a] == [d.metrics for d in b]
    assert [d.metrics.net_pips for d in a] != [d.metrics.net_pips for d in c]


# net pips of draws 0, 1 and 2, seeded [42, d], on the market below
GOLDEN_DRAWS = [-7.525419, -33.275433, -7.987052]


def golden_market():
    spread = {b: 1.0 + b % 5 for b in range(400)}
    return env_for([(0, 200), (220, 400)], spread_by_bar=spread)


def test_the_first_seed_42_random_baseline_draws_are_golden():
    draws = evaluation.random_baseline(golden_market(), (8, 4), draws=3)
    assert [d.position_changes for d in draws] == [(8, 4)] * 3
    nets = [d.metrics.net_pips for d in draws]
    assert nets == pytest.approx(GOLDEN_DRAWS, abs=1e-5)


def test_another_seed_misses_the_golden_draws():
    draws = evaluation.random_baseline(golden_market(), (8, 4), draws=3, seed=43)
    nets = [d.metrics.net_pips for d in draws]
    assert nets != pytest.approx(GOLDEN_DRAWS, abs=1e-5)


# --- Verdict ------------------------------------------------------------------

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
    tie = GOOD["agent_net" if "net" in field else "agent_sharpe"]
    v = evaluation.verdict(**{**GOOD, field: tie})
    assert not v.passed
    assert len(v.reasons) == 1


@pytest.mark.parametrize(
    "field,value", [("hold_net", 11.0), ("hold_sharpe", 0.5), ("random_net", 99.0)]
)
def test_verdict_fails_when_a_baseline_is_ahead(field, value):
    assert not evaluation.verdict(**{**GOOD, field: value}).passed


def test_a_permanently_flat_agent_fails_even_when_it_outscores_both_baselines():
    flat = {**GOOD, "agent_net": 0.0, "agent_sharpe": 0.0, "agent_changes": 0}
    v = evaluation.verdict(**flat)
    assert not v.passed
    assert any("Position change" in r for r in v.reasons)
