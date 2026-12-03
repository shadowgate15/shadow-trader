"""The interactive candlestick viewer of the test period, built from the trace.

:func:`write_viewer` is the one entry point: it takes the per-Bar trace
(:attr:`evaluation.Score.trace`, see :data:`evaluation.TRACE_SCHEMA`) and
writes one self-contained HTML page (apart from the chart library, see ADR
0001).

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


def segments(cols: Columns) -> list[dict]:
    """Each Segment's extent, from its first (Warm-up) Bar to its last, and label.

    The label numbers Segments from 1 within the test period and gives the
    first Bar's UTC day, e.g. ``S12 · Mon 18 Aug``.
    """
    out = []
    for first, last in _segment_rows(cols):
        index = cols["segment"][first]
        day = datetime.fromtimestamp(cols["time"][first], UTC)
        label = f"S{index + 1} · {day:%a} {day.day} {day:%b}"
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
    "segments": segments,
    "warm_up": warm_up,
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
