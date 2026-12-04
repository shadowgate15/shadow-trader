"""A Proposal: the ``Iteration N: <change>`` issue diagnose files, from the
script's check of its shape to the comment that closes it with a verdict."""

import re
from dataclasses import dataclass

SECTIONS = (
    "Diagnosis",
    "Lever",
    "Change",
    "Hypothesis",
    "Expected effect",
    "Related prior iterations",
    "Probes run",
    "Tests for `implement`",
)
LABEL = "loop-iteration"


@dataclass(frozen=True)
class Issue:
    number: int
    url: str
    title: str
    body: str


def _heading(line: str) -> str | None:
    """A Markdown heading's text, compared without backticks or case."""
    m = re.match(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
    return m and m[1].replace("`", "").strip().lower()


def _sections(body: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in body.splitlines():
        name = _heading(line)
        if name is not None:
            current = found.setdefault(name, [])
        elif current is not None:
            current.append(line)
    return found


def problems(issue: Issue | None, n: int) -> list[str]:
    """Why ``issue`` isn't a complete Proposal for iteration ``n`` (empty if it is)."""
    if issue is None:
        return ["the issue does not exist"]
    found = []
    if not issue.title.startswith(f"Iteration {n}:"):
        found.append(f"its title does not start 'Iteration {n}:'")
    sections = _sections(issue.body)
    missing = [s for s in SECTIONS if s.replace("`", "").lower() not in sections]
    if missing:
        found.append("it lacks the section(s) " + ", ".join(missing))
    return found


def lever(issue: Issue) -> str | None:
    """The first non-blank line of the Lever section."""
    lines = _sections(issue.body).get("lever", [])
    return next((line.strip() for line in lines if line.strip()), None)


def _num(x: float | None, places: int = 1) -> str:
    return "—" if x is None else f"{x:,.{places}f}"


def closing_comment(record: dict, code: str) -> str:
    """The comment that closes an iteration's issue: outcome, reason, numbers,
    and where its code is (``code``: the commit or the ref)."""
    reason = f" (`{record['reason']}`)" if record["reason"] else ""
    lines = [f"**Loop verdict: {record['outcome']}{reason}.**", ""]
    if record.get("detail"):
        lines += [record["detail"], ""]
    lines += [f"Code: {code}", ""]
    if record["seeds"]:
        lines += [
            "| Seed | Test net (pips) | Sharpe | Max DD (pips) | Changes |",
            "| - | - | - | - | - |",
        ]
        lines += [
            f"| {s['seed']} | {_num(s['net_pips'])} | {s['sharpe']:.4f} | "
            f"{_num(s['max_drawdown_pips'])} | {s['position_changes']} |"
            for s in record["seeds"]
        ]
        a = record["aggregate"]
        lines += [
            "",
            f"Mean {_num(a['mean'])} ± {_num(a['se'])} SE; delta vs Incumbent "
            f"{_num(a['delta'])}; keep threshold {_num(a['threshold'])}.",
            "",
        ]
        for name, c in record["criteria"].items():
            verdict = "pass" if c["passed"] else "FAIL"
            lines.append(
                f"- {name} {verdict}: {c['rule']} "
                f"({_num(c['value'], 4)} vs {_num(c['threshold'], 4)})"
            )
    else:
        lines.append("Not scored.")
    return "\n".join(lines) + "\n"
