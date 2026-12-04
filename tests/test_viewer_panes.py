"""The series of the three panes under the price chart, from a hand-built trace.

Every expected value is worked out by hand from the table in :func:`pane_trace`.
"""

import json
import re
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pytest

from shadow_trader import evaluation, viewer

M5 = timedelta(minutes=5)
MON = datetime(2025, 8, 18, 9, 0, tzinfo=UTC)
TUE = datetime(2025, 8, 19, 0, 0, tzinfo=UTC)  # after a Gap

LONG, FLAT, SHORT = 1.0, 0.0, -1.0


def pane_trace():
    """Two Segments (indices 0 and 2) across a Gap, 2 Warm-up Bars each.

    ``(segment, action, position, reward, cost_charged, bar_spread_cost,
    time_in_position)`` per row:
    """
    rows = [
        # Segment 0: rows 0-6
        (0, None, FLAT, None, 0.0, 0.6, None),  # 0 Warm-up
        (0, None, FLAT, None, 0.0, 0.7, None),  # 1 Warm-up
        (0, "long", LONG, -0.8, 0.8, 0.8, 0),  # 2 entry
        (0, "long", LONG, 1.0, 0.0, 0.9, 1),  # 3
        (0, "short", SHORT, -1.5, 1.5, 0.75, 2),  # 4 direct reversal
        (0, "flat", FLAT, -0.5, 0.5, 0.5, 1),  # 5 the Agent's own exit
        (0, None, FLAT, None, 0.0, 0.4, None),  # 6 last Bar
        # Segment 2: rows 7-11
        (2, None, FLAT, None, 0.0, 1.1, None),  # 7 Warm-up
        (2, None, FLAT, None, 0.0, 1.2, None),  # 8 Warm-up
        (2, "flat", FLAT, 0.0, 0.0, 1.3, 0),  # 9
        # 10 entry on the last Action row: its cost includes the final flatten
        (2, "short", SHORT, -2.8, 2.8, 1.4, 1),
        (2, None, FLAT, None, 0.0, 1.5, None),  # 11 last Bar, force-flattened
    ]
    return pa.Table.from_pylist(
        [
            {
                "time": (MON if seg == 0 else TUE) + k * M5,
                "segment": seg,
                "open": 1.1,
                "high": 1.1002,
                "low": 1.0998,
                "close": 1.1001,
                "action": action,
                "position": position,
                "net_pnl": reward,
                "cost_charged": cost,
                "bar_spread_cost": spread,
                "time_in_position": tip,
            }
            for k, (seg, action, position, reward, cost, spread, tip) in enumerate(rows)
        ],
        schema=evaluation.TRACE_SCHEMA,
    )


def derived(tmp_path):
    path = tmp_path / "viewer.html"
    viewer.write_viewer(pane_trace(), path)
    m = re.search(
        r'<script id="derived" type="application/json">(.*?)</script>',
        path.read_text(),
        re.S,
    )
    assert m, "no derived script"
    return json.loads(m.group(1))


def test_the_bars_spread_cost_sits_at_its_own_bar_but_not_warm_up_or_last(tmp_path):
    assert derived(tmp_path)["bar_spread_cost"] == [
        *(None, None, 0.8, 0.9, 0.75, 0.5, None),
        *(None, None, 1.3, 1.4, None),
    ]


def test_spread_cost_paid_sits_at_the_candle_after_its_row(tmp_path):
    # row k's cost_charged at candle k+1, within its Segment; the last Action row's,
    # which includes the final flatten, lands on the last Bar
    assert derived(tmp_path)["spread_cost_paid"] == [
        *(None, None, None, 0.8, 0.0, 1.5, 0.5),
        *(None, None, None, 0.0, 2.8),
    ]


def test_time_in_position_sits_at_its_own_bar_but_not_warm_up_or_last(tmp_path):
    assert derived(tmp_path)["time_in_position"] == [
        *(None, None, 0, 1, 2, 1, None),
        *(None, None, 0, 1, None),
    ]


def test_time_in_position_is_coloured_by_the_position_held_over_its_candle(tmp_path):
    # the page colours each Time in position point by D.held at the same candle
    got = derived(tmp_path)
    points = [
        (tip, held)
        for tip, held in zip(got["time_in_position"], got["held"], strict=True)
        if tip is not None
    ]
    assert points == [(0, FLAT), (1, LONG), (2, LONG), (1, SHORT), (0, FLAT), (1, FLAT)]


def test_cumulative_net_steps_at_earning_candles_and_ends_at_net_pips(tmp_path):
    # whole period, not reset per Segment; row k's Reward steps candle k+1
    assert derived(tmp_path)["cumulative_net"] == pytest.approx(
        [
            *(0.0, 0.0, 0.0, -0.8, 0.2, -1.3, -1.8),
            *(-1.8, -1.8, -1.8, -1.8, -4.6),
        ]
    )
