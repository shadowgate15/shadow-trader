"""Synthetic test-period-shaped data shared by every probe (stdlib only).

68 Segments of M5 Mid Bars, 93,080 Bars in all, each Segment one trading week
(Sunday 22:00 UTC onward) separated by a weekend Gap. A random Position
(-1/0/+1) changes now and then; each change is a marker, each non-flat stretch
a shaded span. Not real market data.
"""

import datetime as dt
import random

N_BARS = 93_080
N_SEGMENTS = 68
BAR = dt.timedelta(minutes=5)
P_CHANGE = 0.04  # chance per Bar that the Position changes


def make(seed: int = 42) -> dict:
    rng = random.Random(seed)
    per_seg = [N_BARS // N_SEGMENTS] * N_SEGMENTS
    for i in range(N_BARS - sum(per_seg)):
        per_seg[i] += 1
    start = dt.datetime(2024, 1, 7, 22, 0, tzinfo=dt.UTC)  # a Sunday
    t, o, h, lo, c, seg = [], [], [], [], [], []
    price = 1.08
    for s, n in enumerate(per_seg):
        week0 = start + dt.timedelta(weeks=s)
        for k in range(n):
            ts = week0 + k * BAR
            op = price
            cl = op + rng.gauss(0, 0.0002)
            hi = max(op, cl) + abs(rng.gauss(0, 0.0001))
            lw = min(op, cl) - abs(rng.gauss(0, 0.0001))
            t.append(int(ts.timestamp()))
            o.append(round(op, 5))
            h.append(round(hi, 5))
            lo.append(round(lw, 5))
            c.append(round(cl, 5))
            seg.append(s)
            price = cl
    # Position per Bar, starting and ending flat in each Segment.
    pos, changes, spans, pnl = [], [], [], []
    cum = 0.0
    cur, span_start = 0, None
    for i in range(N_BARS):
        last_of_seg = i + 1 == N_BARS or seg[i + 1] != seg[i]
        new = cur
        if last_of_seg:
            new = 0
        elif rng.random() < P_CHANGE:
            new = rng.choice([p for p in (-1, 0, 1) if p != cur])
        if new != cur:
            changes.append((i, new))
            if cur != 0:
                spans.append((span_start, i, cur))
            span_start = i if new != 0 else None
            cur = new
        pos.append(cur)
        if i + 1 < N_BARS and seg[i + 1] == seg[i]:
            cum += cur * (c[i + 1] - c[i]) * 1e4
        pnl.append(round(cum, 2))
    return dict(
        time=t,
        open=o,
        high=h,
        low=lo,
        close=c,
        segment=seg,
        position=pos,
        changes=changes,
        spans=spans,
        pnl=pnl,
    )


if __name__ == "__main__":
    d = make()
    print(
        len(d["time"]),
        "bars,",
        len(set(d["segment"])),
        "segments,",
        len(d["changes"]),
        "changes,",
        len(d["spans"]),
        "spans",
    )
