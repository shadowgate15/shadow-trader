"""Markdown pieces shared by the Ledger, the closing comments and the report."""


def num(x: float | None, places: int = 1) -> str:
    """``x`` with thousands separators, or an em dash for None."""
    return "—" if x is None else f"{x:,.{places}f}"


def issue_link(record: dict) -> str:
    """A record's Proposal as a link, ``baseline`` for record 0, else a dash."""
    issue = record["issue"]
    if issue is None:
        return "baseline" if record["n"] == 0 else "—"
    return f"[#{issue['number']} {issue['title']}]({issue['url']})"


def criteria_lines(criteria: dict[str, dict]) -> list[str]:
    """One bullet per Profitable and Safe criterion: verdict, rule and numbers."""
    return [
        f"- {name} {'pass' if c['passed'] else 'FAIL'}: {c['rule']} "
        f"({num(c['value'], 4)} vs {num(c['threshold'], 4)})"
        for name, c in criteria.items()
    ]
