# ruff: noqa: E501  (throwaway probe; long lines are inline JS)
"""Write one offline HTML file per variant from synth.make().

Usage: python build.py VARIANT OUTDIR [JS_DIR]
  plotly_dates      date x-axis, one rangebreak per Gap, SVG markers, vrect spans
  plotly_dates_bare same without markers/spans/pane (candles + rangebreaks only)
  plotly_index      Bar-index x-axis, scattergl markers, vrect spans
  bokeh_webgl       Bar-index x, WebGL vbar candles, quad spans, linked pane
  bokeh_canvas      same with the default canvas backend
  lwc / lwc_conflation  lightweight-charts standalone JS inlined (JS_DIR needed)
  echarts           ECharts min JS inlined, category axis (JS_DIR needed)
Every variant except *_bare has: candles, Position-change markers, held-Position
spans, hover, and a second pane of cumulative pips sharing the x-axis.
"""

import datetime as dt
import json
import pathlib
import sys

import synth

variant, out = sys.argv[1], pathlib.Path(sys.argv[2])
js_dir = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=True)
d = synth.make()
n = len(d["time"])
path = out / f"{variant}.html"


def iso(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, dt.UTC).strftime("%Y-%m-%d %H:%M")


def gaps():
    """(last bar time, next bar time) for each Gap between Segments."""
    s = d["segment"]
    return [(d["time"][i], d["time"][i + 1]) for i in range(n - 1) if s[i + 1] != s[i]]


if variant.startswith("plotly"):
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    bare = variant.endswith("_bare")
    index_x = variant == "plotly_index"
    t = np.array(d["time"], dtype="datetime64[s]")
    xs = np.arange(n, dtype=np.int32) if index_x else t
    rows = 1 if bare else 2
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25][:rows],
        vertical_spacing=0.02,
    )
    arr = {
        k: np.array(d[k], dtype=np.float64) for k in ("open", "high", "low", "close")
    }
    fig.add_trace(
        go.Candlestick(
            x=xs,
            **arr,
            name="Mid",
            text=[iso(x) for x in d["time"]] if index_x else None,
        ),
        row=1,
        col=1,
    )
    fig.update_layout(xaxis_rangeslider_visible=False)
    if not bare:
        idx = np.array([i for i, _ in d["changes"]])
        newpos = np.array([p for _, p in d["changes"]])
        Scatter = go.Scattergl if index_x else go.Scatter  # rangebreaks: no scattergl
        fig.add_trace(
            Scatter(
                x=xs[idx],
                y=arr["low"][idx] - 0.0003,
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    size=8,
                    color=np.where(
                        newpos > 0, "green", np.where(newpos < 0, "red", "gray")
                    ),
                ),
                text=[f"Position -> {p}" for p in newpos],
                name="changes",
            ),
            row=1,
            col=1,
        )
        # One layout.shapes list set at once: calling fig.add_vrect() 2,403 times
        # did not finish within 3 minutes in this probe.
        X = (lambda i: int(i)) if index_x else (lambda i: iso(d["time"][i]))
        fig.update_layout(
            shapes=[
                dict(
                    type="rect",
                    xref="x",
                    yref="y domain",
                    x0=X(a),
                    x1=X(b),
                    y0=0,
                    y1=1,
                    fillcolor="green" if p > 0 else "red",
                    opacity=0.1,
                    line_width=0,
                    layer="below",
                )
                for a, b, p in d["spans"]
            ]
        )
        fig.add_trace(
            go.Scatter(x=xs, y=np.array(d["pnl"]), mode="lines", name="cum pips"),
            row=2,
            col=1,
        )
    if not index_x:
        # Each Gap removed by its own rangebreak (values + dvalue in ms).
        rbs = [
            dict(values=[iso(a + 300)], dvalue=(b - a - 300) * 1000) for a, b in gaps()
        ]
        fig.update_xaxes(rangebreaks=rbs)
    fig.write_html(path, include_plotlyjs=True, full_html=True)

elif variant in ("bokeh_webgl", "bokeh_canvas"):
    import numpy as np
    from bokeh.io import output_file, save
    from bokeh.layouts import column
    from bokeh.models import ColumnDataSource, CustomJSTickFormatter, HoverTool

    x = np.arange(n)
    o, h, lo, c = (np.array(d[k]) for k in ("open", "high", "low", "close"))
    src = ColumnDataSource(
        dict(
            x=x,
            open=o,
            high=h,
            low=lo,
            close=c,
            time=np.array(d["time"]) * 1000,
            color=np.where(c >= o, "#26a69a", "#ef5350"),
        )
    )
    from bokeh.plotting import figure

    fmt = CustomJSTickFormatter(
        args=dict(src=src),
        code="""
        const t = src.data.time; const i = Math.round(tick);
        if (i < 0 || i >= t.length) return '';
        return new Date(t[i]).toISOString().slice(0, 16).replace('T', ' ');""",
    )
    backend = "webgl" if variant == "bokeh_webgl" else "canvas"
    p = figure(
        output_backend=backend,
        width=1400,
        height=600,
        tools="xpan,xwheel_zoom,box_zoom,reset",
        active_scroll="xwheel_zoom",
    )
    p.xaxis.formatter = fmt
    sp = d["spans"]
    p.quad(
        left=[a for a, _, _ in sp],
        right=[b for _, b, _ in sp],
        bottom=float(lo.min()),
        top=float(h.max()),
        color=["green" if s > 0 else "red" for *_, s in sp],
        alpha=0.1,
    )
    # WebGL glyphs only: wick as a thin vbar (segment() is not in the WebGL list).
    p.vbar("x", 0.1, "low", "high", color="color", source=src)
    body = p.vbar("x", 0.7, "open", "close", color="color", source=src)
    p.add_tools(
        HoverTool(
            renderers=[body],
            tooltips=[
                ("time", "@time{%F %H:%M}"),
                ("O", "@open{0.00000}"),
                ("H", "@high{0.00000}"),
                ("L", "@low{0.00000}"),
                ("C", "@close{0.00000}"),
            ],
            formatters={"@time": "datetime"},
        )
    )
    idx = [i for i, _ in d["changes"]]
    p.scatter(
        [x[i] for i in idx],
        [lo[i] - 0.0003 for i in idx],
        marker="triangle",
        size=8,
        color=[
            "green" if q > 0 else "red" if q < 0 else "gray" for _, q in d["changes"]
        ],
    )
    p2 = figure(
        output_backend=backend,
        width=1400,
        height=200,
        x_range=p.x_range,
        tools="xpan,xwheel_zoom,reset",
    )
    p2.xaxis.formatter = fmt
    p2.line(x, np.array(d["pnl"]))
    output_file(path, mode="inline", title=variant)
    save(column(p, p2))

elif variant.startswith("lwc"):
    js = (js_dir / "lightweight-charts.standalone.production.js").read_text()
    # Columnar payload; per-point objects are built in the page (smaller file).
    data_obj = dict(
        t=d["time"],
        o=d["open"],
        h=d["high"],
        l=d["low"],
        c=d["close"],
        pos=d["position"],
        pnl=d["pnl"],
        ch=d["changes"],
    )
    conflate = "true" if variant == "lwc_conflation" else "false"
    data = json.dumps(data_obj, separators=(",", ":"))
    path.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>{variant}</title>
<script>{js}</script></head><body style="margin:0">
<div id="c" style="width:1400px;height:800px"></div>
<script id="data" type="application/json">{data}</script>
<script>
const R = JSON.parse(document.getElementById('data').textContent);
const D = {{
  candles: R.t.map((t, i) => ({{time: t, open: R.o[i], high: R.h[i], low: R.l[i], close: R.c[i]}})),
  // Shading: histogram on a hidden overlay scale, value 1 where a Position is held.
  shade: R.t.map((t, i) => ({{time: t, value: 1, color: R.pos[i] > 0 ? 'rgba(0,128,0,0.12)'
    : R.pos[i] < 0 ? 'rgba(255,0,0,0.12)' : 'rgba(0,0,0,0)'}})),
  pnl: R.t.map((t, i) => ({{time: t, value: R.pnl[i]}})),
  markers: R.ch.map(([i, p]) => ({{time: R.t[i], position: p >= 0 ? 'belowBar' : 'aboveBar',
    shape: p > 0 ? 'arrowUp' : p < 0 ? 'arrowDown' : 'circle',
    color: p > 0 ? 'green' : p < 0 ? 'red' : 'gray', text: 'Position ' + p}})),
}};
const L = LightweightCharts;
const chart = L.createChart(document.getElementById('c'), {{
  timeScale: {{timeVisible: true, minBarSpacing: 0.001, enableConflation: {conflate}}},
}});
const shade = chart.addSeries(L.HistogramSeries, {{priceScaleId: 'shade',
  priceLineVisible: false, lastValueVisible: false}}, 0);
chart.priceScale('shade').applyOptions({{visible: false, scaleMargins: {{top: 0, bottom: 0}}}});
shade.setData(D.shade);
const candles = chart.addSeries(L.CandlestickSeries, {{}}, 0);
candles.setData(D.candles);
L.createSeriesMarkers(candles, D.markers);
const pnl = chart.addSeries(L.LineSeries, {{lineWidth: 1}}, 1);
pnl.setData(D.pnl);
chart.panes()[1].setHeight(180);
window.__chart = chart; window.__candles = candles;
</script></body></html>""")

elif variant == "echarts":
    js = (js_dir / "echarts.min.js").read_text()
    cats = [iso(t) for t in d["time"]]
    ohlc = [
        [o, c, lo, h]
        for o, h, lo, c in zip(d["open"], d["high"], d["low"], d["close"], strict=True)
    ]  # ECharts order
    marks = [[cats[i], d["low"][i] - 0.0003, p] for i, p in d["changes"]]
    areas = [
        [
            {
                "xAxis": cats[a],
                "itemStyle": {
                    "color": "rgba(0,128,0,0.1)" if p > 0 else "rgba(255,0,0,0.1)"
                },
            },
            {"xAxis": cats[b]},
        ]
        for a, b, p in d["spans"]
    ]
    opt = {
        "animation": False,
        "tooltip": {"trigger": "axis"},
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "grid": [
            {"left": 60, "right": 20, "top": 20, "height": "60%"},
            {"left": 60, "right": 20, "top": "75%", "height": "18%"},
        ],
        "xAxis": [
            {"type": "category", "data": cats, "gridIndex": 0},
            {"type": "category", "data": cats, "gridIndex": 1},
        ],
        "yAxis": [{"scale": True, "gridIndex": 0}, {"scale": True, "gridIndex": 1}],
        "dataZoom": [
            {"type": "inside", "xAxisIndex": [0, 1]},
            {"type": "slider", "xAxisIndex": [0, 1]},
        ],
        "series": [
            {
                "type": "candlestick",
                "data": ohlc,
                "large": True,
                "markArea": {"silent": True, "data": areas},
            },
            {"type": "scatter", "data": marks, "symbol": "triangle", "symbolSize": 8},
            {
                "type": "line",
                "data": d["pnl"],
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "showSymbol": False,
                "sampling": "lttb",
            },
        ],
    }
    path.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>echarts</title>
<script>{js}</script></head><body style="margin:0">
<div id="c" style="width:1400px;height:800px"></div>
<script id="data" type="application/json">{json.dumps(opt, separators=(",", ":"))}</script>
<script>
const chart = echarts.init(document.getElementById('c'));
chart.setOption(JSON.parse(document.getElementById('data').textContent));
window.__chart = chart;
</script></body></html>""")

else:
    raise SystemExit(f"unknown variant {variant}")

print(f"{path.name}\t{path.stat().st_size}")
