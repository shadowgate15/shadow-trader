# ruff: noqa: E501, B023  (throwaway probe; long lines are inline JS)
"""Open each HTML file with every non-file:// request blocked; list blocked URLs,
page errors and whether chart elements were drawn.

Usage: python offline_check.py OUTDIR VARIANT [VARIANT ...]
"""

import json
import pathlib
import sys

from playwright.sync_api import sync_playwright

out = pathlib.Path(sys.argv[1])
with sync_playwright() as pw:
    br = pw.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"])
    for v in sys.argv[2:]:
        ctx = br.new_context(offline=True)
        page = ctx.new_page()
        blocked, errors = [], []
        page.route(
            "**/*",
            lambda r: (
                r.continue_()
                if r.request.url.startswith("file:")
                else (blocked.append(r.request.url), r.abort())
            ),
        )
        page.on("pageerror", lambda e: errors.append(str(e)[:200]))
        page.goto((out / f"{v}.html").as_uri(), wait_until="load", timeout=300_000)
        page.wait_for_timeout(5000)
        drawn = page.evaluate("""() => ({canvas: document.querySelectorAll('canvas').length,
            svgPaths: document.querySelectorAll('svg path').length})""")
        print(
            json.dumps(dict(variant=v, blocked=blocked, errors=errors, **drawn)),
            flush=True,
        )
        ctx.close()
    br.close()
