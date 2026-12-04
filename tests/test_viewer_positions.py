"""The viewer's Position marks and legend line 2, derived from a hand-built trace.

The trace has a long, a direct reversal to short, the Agent's own exit, and a
Segment whose last Action row holds a Position (the final flatten). Every
expected value below is worked out by hand from the table in
:func:`position_trace`.
"""

import json
import re
from datetime import UTC, datetime, timedelta

import pyarrow as pa

from shadow_trader import evaluation, viewer

M5 = timedelta(minutes=5)
MON = datetime(2025, 8, 18, 9, 0, tzinfo=UTC)
TUE = datetime(2025, 8, 19, 0, 0, tzinfo=UTC)  # after a Gap

LONG, FLAT, SHORT = 1.0, 0.0, -1.0


def position_trace():
    """Two scored Segments (indices 0 and 2) across a Gap, 2 Warm-up Bars each.

    ``(time, segment, action, position, reward, cost_charged)`` per row:
    """
    rows = [
        # Segment 0: rows 0-7
        (MON, 0, None, FLAT, None, 0.0),  # 0 Warm-up
        (MON + M5, 0, None, FLAT, None, 0.0),  # 1 Warm-up
        (MON + 2 * M5, 0, "long", LONG, -0.25, 0.75),  # 2 entry
        (MON + 3 * M5, 0, "long", LONG, 1.0, 0.0),  # 3
        (MON + 4 * M5, 0, "short", SHORT, -2.0, 1.5),  # 4 direct reversal
        (MON + 5 * M5, 0, "short", SHORT, 0.5, 0.0),  # 5
        (MON + 6 * M5, 0, "flat", FLAT, -0.75, 0.75),  # 6 the Agent's own exit
        (MON + 7 * M5, 0, None, FLAT, None, 0.0),  # 7 last Bar
        # Segment 2: rows 8-12
        (TUE, 2, None, FLAT, None, 0.0),  # 8 Warm-up
        (TUE + M5, 2, None, FLAT, None, 0.0),  # 9 Warm-up
        (TUE + 2 * M5, 2, "flat", FLAT, 0.0, 0.0),  # 10
        # 11 entry on the last Action row: Reward and cost include the final flatten
        (TUE + 3 * M5, 2, "long", LONG, -1.5, 1.5),
        (TUE + 4 * M5, 2, None, FLAT, None, 0.0),  # 12 last Bar, force-flattened
    ]
    return pa.Table.from_pylist(
        [
            {
                "time": time,
                "segment": segment,
                "open": 1.1,
                "high": 1.1002,
                "low": 1.0998,
                "close": 1.1001,
                "action": action,
                "position": position,
                "net_pnl": reward,
                "cost_charged": cost,
                "bar_spread_cost": 0.75,
                "time_in_position": None if k in (0, 1, 7, 8, 9, 12) else 0,
            }
            for k, (time, segment, action, position, reward, cost) in enumerate(rows)
        ],
        schema=evaluation.TRACE_SCHEMA,
    )


def derived(tmp_path):
    path = tmp_path / "viewer.html"
    viewer.write_viewer(position_trace(), path)
    m = re.search(
        r'<script id="derived" type="application/json">(.*?)</script>',
        path.read_text(),
        re.S,
    )
    assert m, "no derived script"
    return json.loads(m.group(1))


def test_bands_cover_the_candles_each_position_earned(tmp_path):
    # row k's Position is shaded on candle k+1; the band the final flatten closes
    # runs to the Segment's last Bar, i.e. up to the next Segment's divider
    assert derived(tmp_path)["bands"] == [
        {"from": 3, "to": 4, "side": "long"},
        {"from": 5, "to": 6, "side": "short"},
        {"from": 12, "to": 12, "side": "long"},
    ]


def test_the_position_held_over_each_candle_is_the_previous_rows(tmp_path):
    assert derived(tmp_path)["held"] == [
        *(FLAT, FLAT, FLAT, LONG, LONG, SHORT, SHORT, FLAT),
        *(FLAT, FLAT, FLAT, FLAT, LONG),
    ]


def test_a_direct_reversal_derives_a_divider_in_the_new_direction(tmp_path):
    # at the first candle the new Position earned
    assert derived(tmp_path)["reversals"] == [{"at": 5, "side": "short"}]


def test_only_a_segment_ending_in_a_position_gets_a_final_flatten_point(tmp_path):
    # Segment 2's last Bar; Segment 0 ends with the Agent's own exit, so no marker
    assert derived(tmp_path)["final_flatten"] == [12]


def test_each_position_change_is_tagged_at_the_bar_whose_close_made_it(tmp_path):
    # none on Warm-up Bars; the final flatten is tagged at the Segment's last Bar
    assert derived(tmp_path)["changes"] == [
        {"at": 2, "kind": "entry"},
        {"at": 4, "kind": "reversal"},
        {"at": 6, "kind": "exit"},
        {"at": 11, "kind": "entry"},
        {"at": 12, "kind": "forced final flatten"},
    ]


def test_the_last_action_rows_whose_reward_includes_the_final_flatten(tmp_path):
    # row 6 is Segment 0's last Action row too, but it was already flat
    assert derived(tmp_path)["includes_final_flatten"] == [11]


def test_cumulative_net_at_a_candle_includes_the_reward_it_earned(tmp_path):
    # candle k carries the Rewards of rows 0..k-1, over the whole period; the
    # right edge is the period's net pips
    assert derived(tmp_path)["cumulative_net"] == [
        *(0.0, 0.0, 0.0, -0.25, 0.75, -1.25, -0.75, -1.5),
        *(-1.5, -1.5, -1.5, -1.5, -3.0),
    ]
