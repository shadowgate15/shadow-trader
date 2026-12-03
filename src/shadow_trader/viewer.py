"""The interactive candlestick viewer of the test period, built from the trace.

:func:`write_viewer` is the one entry point: it takes the per-Bar trace
(:attr:`evaluation.Score.trace`, see :data:`evaluation.TRACE_SCHEMA`) and
writes one self-contained HTML page (apart from the chart library, see ADR
0001). Each Bar is drawn as a candle; "candle" means only that glyph.

Python derives every mark the page draws, so all domain arithmetic is here and
the page's JS only lays out, hovers and navigates. The page gets two embedded
JSON documents:

* ``trace``: the trace as columns, one array per column, with ``time`` as UTC
  seconds (what lightweight-charts wants). Row ``k`` is logical Bar ``k`` on
  the chart's time scale, so Gaps take no space.
* ``derived``: one key per derived structure, each built by its own function
  in :data:`DERIVED`. Add a structure by adding a function there; the page
  reads it as ``derived.<key>``.

Indices in ``derived`` are trace row indices (the chart's logical Bar index),
inclusive at both ends.
"""

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa

from shadow_trader.env import POSITION_NAMES

TEMPLATE = Path(__file__).with_name("viewer_template.html")

Columns = dict[str, list]  # the trace, one list per column


def _columns(trace: pa.Table) -> Columns:
    """The trace as one list per column, ``time`` in UTC seconds."""
    cols = trace.to_pydict()
    cols["time"] = [int(t.timestamp()) for t in cols["time"]]
    return cols


# --- derived structures: one function per concern, registered in DERIVED -----


def _segment_rows(cols: Columns) -> list[tuple[int, int]]:
    """``(first, last)`` row of each Segment, in order, both inclusive."""
    seg = cols["segment"]
    starts = [k for k in range(len(seg)) if k == 0 or seg[k] != seg[k - 1]]
    return list(zip(starts, [s - 1 for s in starts[1:]] + [len(seg) - 1], strict=True))


def _follows_in_segment(cols: Columns, k: int) -> bool:
    """Whether row ``k`` has a previous row in the same Segment."""
    return k > 0 and cols["segment"][k - 1] == cols["segment"][k]


def _where_decided(cols: Columns, values: list) -> list:
    """``values`` at Action rows, None on Warm-up and last Bars (nothing decided)."""
    return [
        v if a is not None else None
        for v, a in zip(values, cols["action"], strict=True)
    ]


def segment_extents(cols: Columns) -> list[dict]:
    """Each Segment's extent, from its first (Warm-up) Bar to its last, and label.

    The label gives the trace's 0-based Segment index (the ``segment`` column)
    and the first Bar's UTC day, e.g. ``S12 · Mon 18 Aug``.
    """
    out = []
    for first, last in _segment_rows(cols):
        index = cols["segment"][first]
        day = datetime.fromtimestamp(cols["time"][first], UTC)
        label = f"S{index} · {day:%a} {day.day} {day:%b}"
        out.append({"segment": index, "from": first, "to": last, "label": label})
    return out


def warm_up(cols: Columns) -> list[bool]:
    """Per row, whether it is a Warm-up Bar: no Action and not its Segment's last.

    A Segment's last Bar has no Action either, but it is an ordinary Bar.
    """
    flags = [a is None for a in cols["action"]]
    for _, last in _segment_rows(cols):
        flags[last] = False
    return flags


# --- Positions: the earning-Bar anchor puts row k's Position on Bar k+1 -------


def held(cols: Columns) -> list[float]:
    """Per Bar, the Position held over it: the previous row's, in its Segment.

    A Segment's first Bar is flat (nothing was chosen before it).
    """
    pos = cols["position"]
    return [
        pos[k - 1] if _follows_in_segment(cols, k) else 0.0 for k in range(len(pos))
    ]


def bands(cols: Columns) -> list[dict]:
    """One band per run of Bars held long or short, ``from``/``to`` inclusive.

    A direct reversal ends one band and starts the next on the following Bar.
    No band while flat.
    """
    out: list[dict] = []
    for k, p in enumerate(held(cols)):
        if p == 0.0:
            continue
        side = POSITION_NAMES[p]
        if out and out[-1]["to"] == k - 1 and out[-1]["side"] == side:
            out[-1]["to"] = k
        else:
            out.append({"from": k, "to": k, "side": side})
    return out


def reversals(cols: Columns) -> list[dict]:
    """A divider where a band switches side with no flat Bar between.

    ``at`` is the first Bar the new Position earned; ``side`` is its side.
    """
    h = held(cols)
    return [
        {"at": k, "side": POSITION_NAMES[h[k]]}
        for k in range(1, len(h))
        if h[k - 1] * h[k] < 0
    ]


def final_flatten(cols: Columns) -> list[int]:
    """The last Bar of each Segment whose last Action row held a Position.

    There the final flatten closed it, not the Agent; the page marks it
    ``forced flat``.
    """
    return [last for _, last in _segment_rows(cols) if cols["position"][last - 1]]


def changes(cols: Columns) -> list[dict]:
    """Each Position change, at the row whose close made it, with its kind.

    ``kind`` is ``entry``, ``exit``, ``reversal`` or ``forced final flatten``
    (the final flatten, at a Segment's last Bar, where no Action closed the
    Position).
    """
    pos, action, h = cols["position"], cols["action"], held(cols)
    out = []
    for k, (before, after) in enumerate(zip(h, pos, strict=True)):
        if before == after:
            continue
        if action[k] is None:
            kind = "forced final flatten"
        elif before * after < 0:
            kind = "reversal"
        else:
            kind = "exit" if after == 0.0 else "entry"
        out.append({"at": k, "kind": kind})
    return out


def includes_final_flatten(cols: Columns) -> list[int]:
    """The last Action rows whose Reward and ``cost_charged`` include the final flatten.

    That is, those that still held a Position: the row before each
    :func:`final_flatten` Bar.
    """
    return [last - 1 for last in final_flatten(cols)]


def cumulative_net(cols: Columns) -> list[float]:
    """Per Bar, the net pips earned over the whole test period up to and with it.

    Row ``k``'s Reward is earned over Bar ``k+1``, so Bar ``k`` sums the
    Rewards of rows before it; the last Bar's value is the period's net pips.
    """
    out, total = [], 0.0
    for reward in cols["reward"]:
        out.append(total)
        total += reward or 0.0
    return out


# --- the panes under the price chart: one value per Bar, None draws nothing ----


def bar_spread_cost(cols: Columns) -> list[float | None]:
    """Per Bar, the Bar's Spread cost, at its own Bar.

    None on Warm-up and last Bars: no Action was decided there.
    """
    return _where_decided(cols, cols["bar_spread_cost"])


def spread_cost_paid(cols: Columns) -> list[float | None]:
    """Per Bar, the Spread cost paid: row ``k``'s ``cost_charged`` at Bar ``k+1``.

    The earning-Bar anchor, like the bands. None where no Action row of the same
    Segment precedes the Bar. A Segment's last Bar carries its last Action row's
    cost, which includes the final flatten.
    """
    cost, action = cols["cost_charged"], cols["action"]
    return [
        cost[k - 1]
        if _follows_in_segment(cols, k) and action[k - 1] is not None
        else None
        for k in range(len(cost))
    ]


def time_in_position(cols: Columns) -> list[int | None]:
    """Per Bar, Time in position as the Agent observed it when deciding there.

    At its own Bar; None on Warm-up and last Bars. The page colours it by
    :func:`held` at the same Bar.
    """
    return _where_decided(cols, cols["time_in_position"])


def strip(cols: Columns) -> list[dict]:
    """One Segment strip cell per Segment: its Bars and its net pips.

    ``bars`` counts Warm-up too, so cells size exactly like the chart.
    ``net_pips`` sums the Segment's Rewards (null on Warm-up, so skipped).
    ``intensity`` is ``|net_pips|`` over the largest ``|net_pips|`` of the
    test period, in ``[0, 1]`` (0 everywhere when every Segment nets 0).
    """
    cells = []
    for first, last in _segment_rows(cols):
        rewards = cols["reward"][first : last + 1]
        net = sum(r for r in rewards if r is not None)
        cells.append(
            {
                "segment": cols["segment"][first],
                "bars": last - first + 1,
                "net_pips": net,
            }
        )
    largest = max((abs(c["net_pips"]) for c in cells), default=0.0)
    for c in cells:
        c["intensity"] = abs(c["net_pips"]) / largest if largest else 0.0
    return cells


# derived structure name -> the function deriving it from the trace's columns
DERIVED: dict[str, Callable[[Columns], object]] = {
    "segment_extents": segment_extents,
    "warm_up": warm_up,
    "held": held,
    "bands": bands,
    "reversals": reversals,
    "final_flatten": final_flatten,
    "changes": changes,
    "includes_final_flatten": includes_final_flatten,
    "cumulative_net": cumulative_net,
    "bar_spread_cost": bar_spread_cost,
    "spread_cost_paid": spread_cost_paid,
    "time_in_position": time_in_position,
    "strip": strip,
}


def derive(cols: Columns) -> dict[str, object]:
    """Every derived structure the page draws, keyed as in :data:`DERIVED`."""
    return {name: fn(cols) for name, fn in DERIVED.items()}


def _embed(value: object) -> str:
    """JSON safe inside a ``<script>`` element: no ``</`` can close it."""
    return json.dumps(value, separators=(",", ":")).replace("</", "<\\/")


def write_viewer(trace: pa.Table, path: Path) -> None:
    """Write the viewer of ``trace`` to ``path`` as one HTML file."""
    cols = _columns(trace)
    slots = {"/*TRACE*/": _embed(cols), "/*DERIVED*/": _embed(derive(cols))}
    # one pass, so embedded data is never searched for a placeholder
    html = re.sub(
        r"/\*(?:TRACE|DERIVED)\*/", lambda m: slots[m[0]], TEMPLATE.read_text()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
