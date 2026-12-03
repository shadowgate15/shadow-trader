import json
import re
from datetime import UTC, datetime, timedelta

import pyarrow as pa

from shadow_trader import evaluation, viewer

M5 = timedelta(minutes=5)
MON = datetime(2025, 8, 18, 9, 0, tzinfo=UTC)  # a Monday
TUE = datetime(2025, 8, 19, 0, 0, tzinfo=UTC)  # after a Gap


def row(time, segment, close, action=None, position=0.0, reward=None, tip=None):
    return {
        "time": time,
        "segment": segment,
        "open": close - 0.0001,
        "high": close + 0.0002,
        "low": close - 0.0003,
        "close": close,
        "action": action,
        "position": position,
        "reward": reward,
        "cost_charged": 0.0,
        "bar_spread_cost": 1.5,
        "time_in_position": tip,
    }


def hand_trace():
    """Two scored Segments (indices 1 and 3) across a Gap; Segment 2 unscored.

    Each has a Warm-up of 2 Bars, then Action rows, then the last Bar (no
    Action, flat).
    """
    rows = [
        # Segment 1: rows 0-5, Warm-up rows 0-1, last row 5
        row(MON, 1, 1.1000),
        row(MON + M5, 1, 1.1001),
        row(MON + 2 * M5, 1, 1.1002, "long", 1.0, 0.5, 0),
        row(MON + 3 * M5, 1, 1.1003, "long", 1.0, 1.0, 0),
        row(MON + 4 * M5, 1, 1.1004, "flat", 0.0, -0.75, 1),
        row(MON + 5 * M5, 1, 1.1005, tip=0),
        # Segment 3: rows 6-10, Warm-up rows 6-7, last row 10
        row(TUE, 3, 1.2000),
        row(TUE + M5, 3, 1.2001),
        row(TUE + 2 * M5, 3, 1.2002, "short", -1.0, -0.5, 0),
        row(TUE + 3 * M5, 3, 1.2003, "short", -1.0, -1.25, 0),
        row(TUE + 4 * M5, 3, 1.2004, tip=1),
    ]
    return pa.Table.from_pylist(rows, schema=evaluation.TRACE_SCHEMA)


def embedded(path, element_id):
    html = path.read_text()
    m = re.search(
        rf'<script id="{element_id}" type="application/json">(.*?)</script>',
        html,
        re.S,
    )
    assert m, f"no {element_id} script"
    return json.loads(m.group(1))


def test_the_embedded_trace_parses_back_to_the_trace_columns(tmp_path):
    trace = hand_trace()
    path = tmp_path / "viewer.html"
    viewer.write_viewer(trace, path)
    data = embedded(path, "trace")
    assert set(data) == set(trace.column_names)
    assert data["time"][0] == int(MON.timestamp())
    assert data["time"][6] == int(TUE.timestamp())
    for name in trace.column_names:
        if name != "time":
            assert data[name] == trace.column(name).to_pylist()


def test_segment_extents_start_at_the_first_warm_up_bar_and_carry_labels(tmp_path):
    path = tmp_path / "viewer.html"
    viewer.write_viewer(hand_trace(), path)
    # labels number Segments from 1 within the test period, like the strip
    assert embedded(path, "derived")["segments"] == [
        {"segment": 1, "from": 0, "to": 5, "label": "S2 · Mon 18 Aug"},
        {"segment": 3, "from": 6, "to": 10, "label": "S4 · Tue 19 Aug"},
    ]


def test_only_warm_up_bars_are_flagged_and_a_segments_last_bar_is_not(tmp_path):
    path = tmp_path / "viewer.html"
    viewer.write_viewer(hand_trace(), path)
    assert embedded(path, "derived")["warm_up"] == [
        *(True, True, False, False, False, False),
        *(True, True, False, False, False),
    ]


PINNED_TAG = """<script src="https://cdn.jsdelivr.net/npm/lightweight-charts@5.3.0/dist/lightweight-charts.standalone.production.js"
        integrity="sha384-qGyrXqhWsMe1Lr86L5fJi0yolgjPNWh66KdDZpqJs28GQzwhNfqrIi26VP6NJ0EP"
        crossorigin="anonymous"></script>"""


def test_the_page_loads_lightweight_charts_by_the_pinned_tag_with_sri(tmp_path):
    path = tmp_path / "viewer.html"
    viewer.write_viewer(hand_trace(), path)
    assert PINNED_TAG in path.read_text()


def test_a_trace_value_containing_a_closing_tag_cannot_end_the_script(tmp_path):
    trace = hand_trace()
    hostile = "</script><script>alert(1)</script>"
    actions = trace.column("action").to_pylist()
    actions[2] = hostile
    trace = trace.set_column(
        trace.column_names.index("action"), "action", pa.array(actions, pa.string())
    )
    path = tmp_path / "viewer.html"
    viewer.write_viewer(trace, path)
    html = path.read_text()
    assert "alert(1)</script>" not in html
    assert embedded(path, "trace")["action"][2] == hostile


def test_strip_cells_count_each_segments_bars_and_sum_its_net_pips(tmp_path):
    trace = hand_trace()
    path = tmp_path / "viewer.html"
    viewer.write_viewer(trace, path)
    cells = embedded(path, "derived")["strip"]
    # Warm-up included in the Bar count; net pips skip the null Warm-up Rewards.
    # Intensity is |net| relative to the largest |net| over the test period.
    assert cells == [
        {"segment": 1, "bars": 6, "net_pips": 0.75, "intensity": 0.75 / 1.75},
        {"segment": 3, "bars": 5, "net_pips": -1.75, "intensity": 1.0},
    ]
    assert sum(c["bars"] for c in cells) == trace.num_rows
    rewards = [r for r in trace.column("reward").to_pylist() if r is not None]
    assert sum(c["net_pips"] for c in cells) == sum(rewards)
