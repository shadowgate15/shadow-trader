# Interactive candlestick libraries for a self-contained HTML file

Research for issue #208 (parent map #207). Researched 2026-12-03. Facts only; no recommendations.

The question: which Python-driven options can write one offline HTML file that draws about 93,000 M5 Mid OHLC Bars (68 Segments split by weekend Gaps), with markers for Position changes, and stays responsive.

## Method and evidence labels

- **[doc]**: official documentation, read through Context7 (library IDs given per section) or the project's own docs site.
- **[pkg]**: read directly from the published package (PyPI wheel or npm tarball) at the stated version: source, bundled JS, `LICENSE`/`NOTICE`, dependency metadata.
- **[measured]**: measured here with the probe scripts in `docs/research/candlestick-viewer-libraries/`.
- Machine: Apple M1 Max, macOS, CPython 3.13.15, uv 0.13.10, numpy 2.5.5. Each library was installed into its own throwaway `uv venv`. Browser timing used Playwright 1.65.3.
- Data: `synth.py` makes synthetic Bars with the real test-set shape: 93,080 Bars in 68 Segments (each a week starting Sunday 22:00 UTC), a random-walk Mid around 1.08, and a synthetic Position track with 3,658 Position changes and 2,403 held-Position spans. The 93,080 / 68 figures match `docs/evaluation-results.md`.
- Every chart file, except the `_bare` one, contains: candles; Position-change markers; shaded spans where a Position is held; hover; and a second pane of cumulative pips that shares the x-axis.
- Version list:
  - plotly 7.2.0 (bundles plotly.js 4.1.1)
  - Bokeh 3.10.2
  - lightweight-charts 5.3.0 (npm)
  - ECharts 6.1.0 (npm)
  - pyecharts 2.1.0
  - `lightweight-charts` Python wrapper 2.1

## plotly (Python 7.2.0, plotly.js 4.1.1)

Context7: `/plotly/plotly.py`, `/plotly/plotly.js`.

**Offline single file**
- `fig.write_html(path, include_plotlyjs=True)` inlines plotly.js. The default is also `True`. `'cdn'` writes a `<script src>` to cdn.plot.ly instead. [doc]
- The docs say the inlined file is about 3 MB larger than the CDN form. [doc]
- The bundled `plotly.min.js` is 4.6 MB. [pkg]
- The file loaded and drew with all network blocked (`offline_check.py`). [measured]
- The inlined JS contains strings `cdn.jsdelivr.net/npm/` and `cdn.plot.ly/un/`, but nothing was fetched at load. [pkg] [measured]
- plotly 6+ base64-encodes numpy typed arrays (float and int dtypes) in the figure JSON. datetime64 x values are written as strings. [doc] [pkg]

**Candlestick rendering and WebGL**
- `go.Candlestick` is SVG only. The bundled plotly.js has no WebGL candlestick or OHLC trace. [pkg]
- WebGL traces are `scattergl`, `splom` and a few others. [doc]
- The docs note that browsers allow only about 8 to 16 WebGL contexts per page. [doc]
- The candlestick trace attributes have no decimation option. [pkg]
- At 93,080 Bars the page held 93,113 SVG `<path>` elements with candles alone, or 99,198 with markers and spans. [measured]

**Gap skipping**
- `layout.xaxis.rangebreaks` on a date axis removes ranges. A range can be given by `bounds` with `pattern` (e.g. weekends, hours), or by `values` with `dvalue`. [doc]
- The docs say rangebreaks are not supported on `scattergl` traces. [doc]
- Here each Gap was given its own rangebreak (67 entries, `values=[last Bar + 5 min]`, `dvalue` = Gap length in ms). [measured]
- Pixel positions of the last Bar before a Segment start, the first Bar of the Segment, and the next Bar were 648.8 / 662.0 / 675.2 px: even spacing, so the Gap was removed. [measured]
- Alternative: an integer Bar-index x-axis with custom tick text. This variant (`plotly_index`) allows `scattergl` markers. [doc] [measured]

**Markers, annotations, shaded spans, hover**
- Markers can be an extra `Scatter`/`Scattergl` trace. [doc]
- `layout.annotations` adds text and arrows. [doc]
- Shaded spans can be `layout.shapes` rects with `yref="y domain"`, or `fig.add_vrect(...)`. [doc]
- Hover is built in for candlestick (shows OHLC) and scatter. [doc]
- Calling `fig.add_vrect` 2,403 times did not finish within 3 minutes. Setting one `layout.shapes` list of 2,403 rects took under a second. [measured]

**Synced sub-panes**
- `make_subplots(rows=2, shared_xaxes=True)` links zoom and pan across rows. `update_xaxes(matches='x')` does the same for subplots made another way. [doc]

**Licence and footprint**
- MIT. [pkg]
- Runtime dependencies: `narwhals`, `packaging`. numpy is optional, but is needed for typed-array encoding. [pkg]
- Installed size: plotly 37 MB (+ numpy 22 MB). [measured]

## Bokeh 3.10.2

Context7: `/bokeh/bokeh`.

**Offline single file**
- `output_file(path, mode="inline")` then `save(...)` inlines BokehJS. The default resources mode is `"cdn"`. [doc]
- Inlined: `bokeh.min.js` (1.3 MB) and, when WebGL is used, `bokeh-gl.min.js` (268 KB). [pkg]
- numpy columns are serialized as gzip-compressed then base64 buffers. [pkg]
- The inlined JS contains a cdn.jsdelivr.net MathJax URL, which is loaded only when math text is used. No request was made with network blocked, and the charts drew (4 canvases inside Bokeh's shadow DOM). [pkg] [measured]

**WebGL, decimation, limits**
- `figure(output_backend="webgl")`. [doc]
- WebGL-accelerated glyphs include `vbar`, `hbar`, `quad`, `rect`, `scatter` (markers), `line`, `multi_line`, `step`, and some others. Glyphs not on the list fall back to canvas. `segment` is not on the list, so the probe drew wicks as thin `vbar`s. [doc]
- Level-of-detail (LOD) downsampling during interaction is controlled by `lod_threshold` (default 2000), `lod_factor` (10), `lod_interval` and `lod_timeout` (500 ms). The docs say LOD is not used when WebGL is enabled. [doc]

**Gap skipping**
- There is no built-in break axis. [doc]
- The docs' candlestick example without gaps uses an integer x and `major_label_overrides` for tick labels. The probe used integer Bar index x with a `CustomJSTickFormatter` that maps index to time. [doc] [measured]
- A datetime x-axis keeps Gaps as empty space. They could be marked with `BoxAnnotation`, but not removed. [doc]

**Markers, annotations, shaded spans, hover**
- Markers via `scatter(marker="triangle", ...)`. [doc]
- Text via `Label`/`LabelSet`. [doc]
- Shaded spans via `quad` (data-driven, used here) or `BoxAnnotation`. [doc] [measured]
- Hover via `HoverTool` with field formatters (e.g. `{%F %H:%M}` datetime). [doc]

**Synced sub-panes**
- Passing the same `x_range` object to several figures links pan and zoom. Layouts via `column`/`gridplot`. [doc] [measured]

**Licence and footprint**
- BSD-3-Clause. [pkg]
- Dependencies: jinja2, narwhals, numpy, packaging, pillow, pyyaml, tornado, xyzservices. [pkg]
- Installed size: bokeh 29 MB, Pillow 12 MB (plus numpy and the rest). [measured]

## TradingView lightweight-charts 5.3.0 (JavaScript, no Python package needed)

Context7: `/tradingview/lightweight-charts`.

**Offline single file**
- The npm package ships `dist/lightweight-charts.standalone.production.js` (198,600 bytes), which defines `window.LightweightCharts`. [pkg]
- Python writes the HTML itself: inline the JS file and a JSON data payload in `<script>` tags. Only the standard library is needed (`json`). [measured]
- Columnar JSON (arrays t/o/h/l/c/…, with per-point objects built in the page) gave a 5.0 MB file. Writing one JSON object per Bar gave 16.4 MB. [measured]
- With network blocked the file loaded with no requests and no errors. [measured]

**Rendering and decimation**
- Draws to HTML canvas (2D), not WebGL. [doc] [pkg]
- Default `barSpacing` is 6 px and `minBarSpacing` is 0.5 px. Showing all 93,080 Bars at once needs `minBarSpacing` below about 0.015 px at a 1,400 px chart width. The probe set 0.001. [doc] [measured]
- Data conflation (since 5.1): `timeScale.enableConflation` (default `false`) merges adjacent points when bar spacing drops below 0.5 px. `conflationThresholdFactor` and `precomputeConflationOnInit` tune it. [doc]

**Gap skipping**
- The time scale places Bars by their index in the data (the visible range API is in "logical" bar indices), so time with no Bars takes no space. [doc]
- Measured pixel positions across a Gap: 650.8 / 664.0 / 677.2 px, which is even spacing. [measured]
- The time scale has `timeVisible`/`secondsVisible` and a custom `tickMarkFormatter`. [doc]

**Markers, annotations, shaded spans, hover**
- Markers via `createSeriesMarkers(series, markers)` (v5). [doc]
  - Shapes: `circle`, `square`, `arrowUp`, `arrowDown`.
  - Positions: `aboveBar`, `belowBar`, `inBar`, `atPriceTop`/`atPriceBottom`/`atPriceMiddle`.
  - Each marker has optional `text`.
  - A marker's `time` must match a data point.
- Price lines via `series.createPriceLine`. [doc]
- No built-in shaded-span primitive. [doc]
  - The probe drew spans as a `HistogramSeries` on a hidden overlay price scale, with per-point colour. [measured]
  - The official plugin examples include `session-highlighting`, `background-shade-series`, `rectangle-drawing-tool` and `vertical-line`. Plugins are custom series and primitives the page author ships themselves. [doc]
- No built-in tooltip. The crosshair and `subscribeCrosshairMove` give the hovered point. The official examples include `tooltip` and `delta-tooltip` plugins. [doc]

**Synced sub-panes**
- v5 panes: `chart.addSeries(SeriesType, options, paneIndex)` stacks panes that share one time scale. `pane.setHeight()` sets pane height. [doc] [measured]
- Separate chart instances can be synced with `timeScale().subscribeVisibleLogicalRangeChange` plus `setVisibleLogicalRange`. [doc]

**Licence**
- Apache-2.0. [pkg]
- The package `NOTICE` requires visible attribution to TradingView with a link to tradingview.com on pages that use it. The `layout.attributionLogo` option (default `true`) shows a TradingView logo link, and the docs say it satisfies the link requirement. [pkg] [doc]

**Python wrapper `lightweight-charts` 2.1 (louisnw01)**
- MIT. Last release 2024-09-28. [pkg]
- Bundles lightweight-charts 4.1.3, not 5.x. [pkg]
- Depends on `pandas` and `pywebview>=5.0.5`; on macOS, pywebview pulls in pyobjc. The package `__init__` imports `chart.py`, which imports `webview`, so pywebview is a hard import even for static output. [pkg]
- `StaticLWC`/`JupyterChart` build an inline HTML string. [pkg]
- Installed footprint: 79 MB. [measured]

## Apache ECharts 6.1.0 (via pyecharts 2.1.0, or hand-written HTML)

Added as a further candidate. Context7: `/apache/echarts`, `/pyecharts/pyecharts`.

**Offline single file**
- `dist/echarts.min.js` is 1,121,883 bytes. Inlined with the option JSON, the probe file was 8.8 MB. With network blocked it made no requests and had no errors. [pkg] [measured]
- pyecharts loads JS from `https://assets.pyecharts.org/assets/v6/` by default. With `RenderOpts(is_embed_js=True)` it downloads the JS over HTTPS at render time and inlines it, so the build step needs network. pyecharts ships no JS itself. [pkg]

**Rendering and decimation**
- Canvas renderer by default (SVG optional). Large-data mode for candlestick: `large` (default `true`), `largeThreshold` 600, `progressive` 3000, `progressiveThreshold` 10000. [doc]
- Line series have `sampling` (e.g. `'lttb'`). [doc]
- The probe used `echarts.min.js`, not the separate `echarts-gl` extension. [measured]

**Gap skipping**
- A `category` x-axis places items by index, so Gaps take no space. The probe used ISO time strings as categories. A `time` axis keeps Gaps as empty space. [doc] [measured]

**Markers, annotations, shaded spans, hover**
- `markPoint`, `markLine` and `markArea` on series. The probe used `markArea` for 2,403 spans and a scatter series for markers. `tooltip` with `trigger: 'axis'` gives hover. [doc] [measured]

**Synced sub-panes**
- Several `grid`s. One `dataZoom` with `xAxisIndex: [0, 1]` zooms both, and `axisPointer.link` syncs the crosshair. [doc] [measured]

**Licence and footprint**
- ECharts Apache-2.0; pyecharts MIT. [pkg]
- pyecharts installed footprint: 5.3 MB. [measured]

## Comparison

| | plotly 7.2 | Bokeh 3.10 | lightweight-charts 5.3 | ECharts 6.1 |
|---|---|---|---|---|
| Offline single file | `include_plotlyjs=True` | `mode="inline"` | inline the standalone JS by hand | inline `echarts.min.js` by hand, or pyecharts `is_embed_js` (network at build) |
| Library JS size | 4.6 MB | 1.3 MB + 0.27 MB (GL) | 0.2 MB | 1.1 MB |
| File at 93,080 Bars, full feature set (raw / gzip) | 15.8 MB / 4.1 MB (date axis) | 6.1 MB / 2.0 MB | 5.0 MB / 1.1 MB | 8.8 MB / 1.6 MB |
| Candle renderer | SVG (no GL candlestick) | WebGL `vbar` or canvas | canvas 2D | canvas (large mode) |
| Decimation | none for candlestick | LOD (off under WebGL) | conflation, opt-in since 5.1 | large/progressive; `sampling` on lines |
| Gap skipping | `rangebreaks` (not with scattergl), or index axis | index axis + tick formatter | built-in (index-based time scale) | category axis |
| Markers | scatter trace | `scatter` | `createSeriesMarkers` | scatter / `markPoint` |
| Shaded spans | `layout.shapes` / `add_vrect` | `quad` / `BoxAnnotation` | no primitive; series or plugin | `markArea` |
| Hover | built in | `HoverTool` | crosshair; tooltip via plugin or own code | `tooltip` |
| Synced sub-panes | `make_subplots(shared_xaxes=True)` | shared `x_range` | v5 panes on one time scale | multi-grid + shared `dataZoom` |
| Licence | MIT | BSD-3-Clause | Apache-2.0 + TradingView attribution NOTICE | Apache-2.0 (pyecharts MIT) |
| Python install | 37 MB + numpy | 29 MB + numpy, Pillow, tornado, … | none (stdlib); wrapper 79 MB, LWC 4.1.3 | none (stdlib); pyecharts 5.3 MB |

## Measurements

Two runs of `measure.py`:
- **GPU**: installed Google Chrome, headless, with hardware WebGL (`ANGLE Metal Renderer: Apple M1 Max`). Raw output: `results_headless_chrome_gpu.jsonl`.
- **Software**: Playwright's headless shell with SwiftShader (software WebGL). Raw output: `results_headless_swiftshader.jsonl`.

How the timings were taken:
- Viewport 1,500 × 900.
- "Settle" is the time from navigation start until the main thread has had no long task (>50 ms) for 1.5 s.
- Each zoom or pan time runs from the API call to two animation frames later:
  - full = all Bars;
  - week = one Segment, 1,369 Bars;
  - day = 288 Bars;
  - pan = the average of 10 (full) or 20 (week) shifted ranges.
- Range changes were driven through each library's API, not by mouse wheel.
- Hover times (about 50 ms in every case) are dominated by the Playwright round trip and do not tell the libraries apart.

GPU run (ms):

| variant | file MB | settle | max long task | zoom full | pan full | zoom week | pan week | zoom day |
|---|---|---|---|---|---|---|---|---|
| lwc | 5.0 | 371 | 175 | 220 | 157 | 27 | 32 | 31 |
| lwc_conflation | 5.0 | 343 | 170 | 90 | 33 | 57 | 31 | 32 |
| echarts | 8.8 | 362 | 271 | 95 | 72 | 31 | 32 | 32 |
| bokeh_webgl | 6.1 | 531 | 429 | 31 | 28 | 29 | 31 | 33 |
| bokeh_canvas | 5.8 | 694 | 607 | 538 | 385 | 384 | 358 | 389 |
| plotly_dates_bare | 12.0 | 1,804 | 1,009 | 952 | 1,010 | 1,091 | 950 | 911 |
| plotly_index | 14.3 | 2,183 | 1,359 | 1,113 | 1,108 | 1,118 | 1,122 | 1,100 |
| plotly_dates | 15.8 | 2,206 | 1,371 | 1,288 | 1,248 | 1,148 | 1,156 | 1,131 |

The software-WebGL run matched the GPU run within about 100 ms for lightweight-charts, ECharts and plotly. Bokeh WebGL was much slower without a GPU: settle 5,034 ms, zoom full 4,431 ms, zoom week 3,654 ms (the canvas variant was not run there).

Observations from these numbers [measured]:
- plotly re-renders take about 1 s at every zoom level, because all SVG candles are redrawn on each relayout.
- Bokeh's WebGL speed depends on a hardware GPU being available to the browser.
- Two lightweight-charts timings differ with conflation on:
  - zoom full: 90 ms on, 220 ms off;
  - pan full: 33 ms on, 157 ms off.
- With 2,403 markArea spans, ECharts stayed under 100 ms.

Caveats:
- One machine, headless browser, synthetic data. The numbers are indicative only.
- Frame rate during a real mouse drag was not measured.

Offline check (`offline_check.py`, every non-`file:` request aborted, context offline). Raw output: `results_offline.jsonl`. Every variant loaded with zero blocked requests and zero page errors, and drew its chart elements. Bokeh's canvases are inside shadow DOM, so they had to be counted there.

## Not verified

- Behaviour in Safari and Firefox. Only Chromium-based browsers were run.
- Memory use of each page.
- Responsiveness to real mouse-wheel and drag interaction, as opposed to API-driven range changes.
- plotly.js behaviour at 93k candles with `rangebreaks` plus a `pattern`-based weekend rule, as opposed to one rangebreak per Gap.
- Whether ECharts `echarts-gl` adds anything for candlesticks.
- Bokeh `BoxAnnotation` performance at 2,403 spans. The probe used one `quad` glyph instead.

## Probe scripts

All are in `docs/research/candlestick-viewer-libraries/` and were run with each library's own venv. Outputs went to a local cache and are not committed.

- `synth.py`: the synthetic Bars.
- `build.py VARIANT OUTDIR [JS_DIR]`: writes one HTML file per variant. `JS_DIR` is the unpacked npm `dist/` directory for the lwc and echarts variants.
- `measure.py OUTDIR VARIANT...`: the timings. Set `MEASURE_CHROME=1` to use installed Chrome with the GPU.
- `offline_check.py OUTDIR VARIANT...`: the network-blocked load check.
