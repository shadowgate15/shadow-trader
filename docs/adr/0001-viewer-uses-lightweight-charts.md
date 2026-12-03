# The candlestick viewer uses lightweight-charts from a pinned CDN script tag

`evaluate` writes the test-period viewer as one HTML file, drawn with TradingView lightweight-charts 5.3.0. The page is written by hand with no Python wrapper and no new Python dependency. The library is loaded from a pinned jsDelivr `<script src>` tag with an SRI `integrity` hash, so opening the viewer needs network. The per-Bar trace is embedded in the page as columnar JSON.

We chose lightweight-charts because it is the only candidate whose time scale skips Gaps by itself (Bars are placed by index). It also gave the smallest file (5.0 MB at 93,080 Bars) and stayed responsive (about 30 ms at week zoom, 90 ms at full zoom with conflation on). The cost is our own page JS for hover tooltips and shaded spans, since the library has no built-in primitive for either. The TradingView attribution logo (`attributionLogo`, on by default) stays on to meet the package NOTICE.

## Considered Options

- **plotly**: candlesticks are SVG only, so every zoom took about 1 s, and the file was 15.8 MB.
- **Bokeh**: fast only with a hardware GPU (zoom 3.6 to 4.4 s with software WebGL), and it brings Pillow, tornado and others.
- **ECharts 6.1**: fast, with hover, spans and synced zoom built in, but the file is larger (8.8 MB) and Gaps need a category axis of time strings. This is the fallback if writing our own tooltip and span code proves too costly.
- **The `lightweight-charts` PyPI wrapper**: bundles 4.1.3, not 5.x, and makes pywebview a hard import.
- **Inlining the library JS instead of a CDN tag**: this would keep the file fully offline. We rejected it to avoid committing a vendored JS file or fetching one when `evaluate` runs.

Measurements and probe scripts: branch `research/candlestick-viewer-libraries`, `docs/research/candlestick-viewer-libraries.md`.
