# ruff: noqa: E501  (throwaway probe; long lines are inline JS)
"""Time load, zoom, pan and hover for each built HTML file in headless Chromium.

Usage: python measure.py OUTDIR VARIANT [VARIANT ...]
Prints one JSON line per variant. "settle" = time from navigation start until
the main thread has been free of long tasks (>50 ms) for 1.5 s. Zoom/pan/hover
times include two animation frames after the action, so they capture any
redraw done on the next frame. Indicative only: one machine, headless browser.
"""

import datetime as dt
import json
import os
import pathlib
import sys
import time

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import synth

out = pathlib.Path(sys.argv[1])
d = synth.make()
T = d["time"]
N = len(T)
W_START = 50 * 1369  # a mid-period Segment start


def iso(i: int) -> str:
    return dt.datetime.fromtimestamp(T[i], dt.UTC).strftime("%Y-%m-%d %H:%M:%S")


INIT = """
window.__lt = [];
new PerformanceObserver(l => { for (const e of l.getEntries()) window.__lt.push([e.startTime, e.duration]); })
  .observe({type: 'longtask', buffered: true});
window.__raf2 = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
"""

# JS: set visible x window to bars [a, b) for each variant. Returns a promise.
SETRANGE = {
    "plotly": """([a, b, ta, tb, idx]) => { const gd = document.querySelector('.js-plotly-plot');
        return Plotly.relayout(gd, {'xaxis.range': idx ? [a, b] : [ta, tb]}); }""",
    "bokeh": """([a, b]) => { const doc = Bokeh.documents[0];
        const p = [...doc.all_models].find(m => m.type === 'Figure');
        p.x_range.setv({start: a, end: b}); }""",
    "lwc": """([a, b]) => __chart.timeScale().setVisibleLogicalRange({from: a, to: b})""",
    "echarts": """([a, b]) => __chart.dispatchAction({type: 'dataZoom', dataZoomIndex: 0,
        startValue: a, endValue: b - 1})""",
}

GAPCHECK = {
    "lwc": """([i]) => { const ts = __chart.timeScale(); const D = __candles.data();
        return [ts.timeToCoordinate(D[i-1].time), ts.timeToCoordinate(D[i].time),
                ts.timeToCoordinate(D[i+1].time)]; }""",
}


def kind(v: str) -> str:
    return next(k for k in SETRANGE if v.startswith(k))


def settle(page, quiet_ms=1500, cap_s=120):
    t_end = time.time() + cap_s
    last = -1
    while time.time() < t_end:
        n = page.evaluate("window.__lt.length")
        if n == last:
            break
        last = n
        page.wait_for_timeout(quiet_ms)
    lt = page.evaluate("window.__lt")
    end = max(
        [s + du for s, du in lt]
        + [page.evaluate("performance.getEntriesByType('navigation')[0].loadEventEnd")]
    )
    return (
        round(end),
        round(sum(du for _, du in lt)),
        round(max([du for _, du in lt] + [0])),
    )


def timed(page, js, arg):
    return page.evaluate(
        """async ([js, arg]) => { const f = eval(js); const t = performance.now();
            await f(arg); await window.__raf2(); return performance.now() - t; }""",
        [js, arg],
    )


def main():
    with sync_playwright() as pw:
        # MEASURE_CHROME=1: installed Google Chrome, headless (hardware GPU via ANGLE Metal);
        # otherwise Playwright's headless shell (software WebGL via SwiftShader).
        if os.environ.get("MEASURE_CHROME"):
            br = pw.chromium.launch(channel="chrome", headless=True)
        else:
            br = pw.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"])
        for v in sys.argv[2:]:
            f = out / f"{v}.html"
            page = br.new_page(viewport={"width": 1500, "height": 900})
            page.add_init_script(INIT)
            page.set_default_timeout(300_000)
            page.goto(f.as_uri(), wait_until="load")
            settle_ms, lt_total, lt_max = settle(page)
            gl = page.evaluate("""() => { const c = document.createElement('canvas').getContext('webgl2');
                if (!c) return null; const e = c.getExtension('WEBGL_debug_renderer_info');
                return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'webgl2'; }""")
            k = kind(v)
            js = SETRANGE[k]
            idx = v == "plotly_index" or k != "plotly"

            def arg(a, b, idx=idx):
                return [a, b, iso(a), iso(min(b, N - 1)), idx]

            res = dict(
                variant=v,
                bytes=f.stat().st_size,
                settle_ms=settle_ms,
                longtask_total_ms=lt_total,
                longtask_max_ms=lt_max,
                webgl=gl,
            )
            res["zoom_full_ms"] = round(timed(page, js, arg(0, N)))
            pans = [
                timed(page, js, arg(1000 * s, N - 1000 * (9 - s))) for s in range(10)
            ]
            res["pan_full_avg_ms"] = round(sum(pans) / len(pans))
            res["zoom_week_ms"] = round(timed(page, js, arg(W_START, W_START + 1369)))
            pans = [
                timed(page, js, arg(W_START + 20 * s, W_START + 1369 + 20 * s))
                for s in range(20)
            ]
            res["pan_week_avg_ms"] = round(sum(pans) / len(pans))
            res["zoom_day_ms"] = round(
                timed(page, js, arg(W_START + 288, W_START + 576))
            )
            # hover: 30 mouse moves across the plot at the week view
            timed(page, js, arg(W_START, W_START + 1369))
            t0 = time.perf_counter()
            for s in range(30):
                page.mouse.move(150 + s * 35, 300)
                page.evaluate("window.__raf2()")
            res["hover_week_avg_ms"] = round((time.perf_counter() - t0) * 1000 / 30)
            if k == "lwc":
                timed(page, js, arg(W_START - 50, W_START + 50))
                res["lwc_gap_x"] = page.evaluate(GAPCHECK["lwc"], [W_START])
            if k == "plotly" and v != "plotly_index":
                timed(page, js, arg(W_START - 50, W_START + 50))
                res["plotly_gap_x"] = page.evaluate(
                    """([a, b, c]) => { const ax = document.querySelector('.js-plotly-plot')._fullLayout.xaxis;
                        return [a, b, c].map(s => Math.round(ax.d2p(s)*10)/10); }""",
                    [iso(W_START - 1), iso(W_START), iso(W_START + 1)],
                )
            print(json.dumps(res), flush=True)
            page.close()
        br.close()


main()
