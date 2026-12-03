"""PROTOTYPE (throwaway, #211): embed trace.json into template.html -> viewer.html.

uv run python prototypes/position-markers/make_trace.py   # needs data/model
uv run python prototypes/position-markers/build.py
open prototypes/position-markers/viewer.html
"""

from pathlib import Path

here = Path(__file__).parent
page = (here / "template.html").read_text()
trace = (here / "trace.json").read_text().replace("</", "<\\/")
(here / "viewer.html").write_text(page.replace("/*TRACE*/", trace))
print(here / "viewer.html")
