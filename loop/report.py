"""The final report, ``loop/report.md``: written by the script itself when a run
stops, committed on the loop branch and used as the draft PR's body.

It is rendered from the Ledger alone, so it reads the same whoever runs it.
"""

from collections import defaultdict
from datetime import datetime
from pathlib import Path

from loop import ledger
from loop.judge import PROFITABLE, SAFE

PATH = ledger.DIR / "report.md"

# Why a run stopped, by StopReason value.
_STOPS = {
    "success": "the Incumbent is Profitable and Safe.",
    "consecutive_rejections": "too many iterations in a row were not kept.",
    "iteration_cap": "the run reached its iteration cap.",
    "no_further_change": "the diagnose session proposed no further change.",
}
NOT_ACHIEVABLE = "not achievable under current scope"


def _num(x: float | None, places: int = 1) -> str:
    return "—" if x is None else f"{x:,.{places}f}"


def _mean_se(r: dict) -> str:
    a = r["aggregate"]
    return f"{_num(a['mean'])} ± {_num(a['se'])}"


def _repo_url(records: list[dict]) -> str | None:
    """The GitHub repository's URL, from any issue the run filed."""
    for r in records:
        if r["issue"] is not None:
            return r["issue"]["url"].rsplit("/issues/", 1)[0]
    return None


def _commit(sha: str, repo_url: str | None) -> str:
    short = f"`{sha[:7]}`"
    return short if repo_url is None else f"[{short}]({repo_url}/commit/{sha})"


def _issue(r: dict) -> str:
    issue = r["issue"]
    if issue is None:
        return "baseline" if r["n"] == 0 else "—"
    return f"[#{issue['number']} {issue['title']}]({issue['url']})"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def title(run_id: str, stop: str) -> str:
    """The draft PR's title."""
    verdict = "" if stop == "success" else f"; {NOT_ACHIEVABLE}"
    return f"Loop run {run_id}: {stop}{verdict}"


def _stop(stop: str) -> list[str]:
    lines = ["## Stop reason", "", f"`{stop}`: {_STOPS[stop]}"]
    if stop != "success":
        lines += ["", f"**The goal is {NOT_ACHIEVABLE}.**"]
    return lines


def _versus(base: dict, inc: dict) -> list[str]:
    lines = [
        "## Baseline vs final Incumbent",
        "",
        f"Baseline: iteration 0 at `{base['commit'][:7]}`. Final Incumbent: "
        f"iteration {inc['n']} ({_issue(inc)}) at `{inc['commit'][:7]}`. "
        "Test net in pips.",
        "",
        "| Seed | Baseline net | Final net | Baseline Sharpe | Final Sharpe "
        "| Baseline max DD | Final max DD |",
        "| - | - | - | - | - | - | - |",
    ]
    for b, f in zip(base["seeds"], inc["seeds"], strict=True):
        lines.append(
            f"| {b['seed']} | {_num(b['net_pips'])} | {_num(f['net_pips'])} | "
            f"{b['sharpe']:.4f} | {f['sharpe']:.4f} | "
            f"{_num(b['max_drawdown_pips'])} | {_num(f['max_drawdown_pips'])} |"
        )
    ba, fa = base["aggregate"], inc["aggregate"]
    n = len(inc["seeds"])
    lines += [
        "",
        "| Aggregate | Baseline | Final |",
        "| - | - | - |",
        f"| Mean ± SE | {_mean_se(base)} | {_mean_se(inc)} |",
        f"| SD | {_num(ba['sd'])} | {_num(fa['sd'])} |",
        f"| Net-positive seeds | {ba['net_positive_seeds']}/{n} "
        f"| {fa['net_positive_seeds']}/{n} |",
        f"| Profitable | {_yes(base['profitable'])} | {_yes(inc['profitable'])} |",
        f"| Safe | {_yes(base['safe'])} | {_yes(inc['safe'])} |",
    ]
    return lines


def _criteria(inc: dict) -> list[str]:
    lines = [
        "## Profitable and Safe",
        "",
        f"The final Incumbent (iteration {inc['n']}) against buy-and-hold. "
        f"Profitable is {', '.join(PROFITABLE)}; Safe is {', '.join(SAFE)}.",
        "",
        "| Criterion | Rule | Value | Threshold | Verdict |",
        "| - | - | - | - | - |",
    ]
    for name, c in inc["criteria"].items():
        rule = c["rule"].replace("|", "\\|")  # S3's |mean| would split the row
        lines.append(
            f"| {name} | {rule} | {_num(c['value'], 4)} | "
            f"{_num(c['threshold'], 4)} | {'pass' if c['passed'] else 'FAIL'} |"
        )
    return lines


def _kept(records: list[dict], repo_url: str | None) -> list[str]:
    kept = [r for r in records if r["outcome"] == "kept"]
    lines = ["## Kept iterations", ""]
    if not kept:
        return [*lines, "None: the final Incumbent is the baseline."]
    lines += [
        "| N | Lever | Proposal | Commit | Mean ± SE | Delta |",
        "| - | - | - | - | - | - |",
    ]
    for r in kept:
        lines.append(
            f"| {r['n']} | {r['lever'] or '—'} | {_issue(r)} | "
            f"{_commit(r['commit'], repo_url)} | {_mean_se(r)} | "
            f"{_num(r['aggregate']['delta'])} |"
        )
    return lines


def _rejections(records: list[dict]) -> list[str]:
    by_reason: dict[str, list[int]] = defaultdict(list)
    for r in records:
        if r["outcome"] in ("rejected", "failed"):
            by_reason[r["reason"]].append(r["n"])
    lines = ["## Rejections", ""]
    if not by_reason:
        return [*lines, "None."]
    lines += ["| Reason | Count | Iterations |", "| - | - | - |"]
    for reason, ns in sorted(by_reason.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        lines.append(f"| `{reason}` | {len(ns)} | {', '.join(map(str, ns))} |")
    return lines


def _duration(seconds: float) -> str:
    minutes, s = divmod(round(seconds), 60)
    h, m = divmod(minutes, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def _cost(records: list[dict]) -> list[str]:
    seconds = sum(
        (
            datetime.fromisoformat(r["ended"]) - datetime.fromisoformat(r["started"])
        ).total_seconds()
        for r in records
    )
    sessions = [s for r in records for s in r["sessions"]]
    usd = sum(s["usd"] for s in sessions)
    return [
        "## Wall time and cost",
        "",
        f"- **Wall time:** {_duration(seconds)} over {len(records)} Ledger "
        "records (the baseline and every iteration)",
        f"- **Claude sessions:** ${usd:,.2f} over {len(sessions)} sessions",
    ]


def _entry(run_id: str, base: dict, inc: dict) -> list[str]:
    hold = base["buy_and_hold"]
    a = inc["aggregate"]
    seeds = ", ".join(str(s["seed"]) for s in inc["seeds"])
    sharpe = sum(s["sharpe"] for s in inc["seeds"]) / len(inc["seeds"])
    worst_dd = max(s["max_drawdown_pips"] for s in inc["seeds"])
    verdict = "PASS" if inc["profitable"] and inc["safe"] else "FAIL"
    return [
        "## Draft `evaluation-results.md` entry",
        "",
        "For the **5-seed loop** section, after review by hand. The script never "
        "writes `evaluation-results.md`; fill in the cost rule and Observation "
        "size before adding it.",
        "",
        "```markdown",
        f"## `{inc['commit'][:7]}`: loop run {run_id}, iteration {inc['n']}",
        "",
        "Regime: COST RULE; Observation size SIZE. Final Incumbent of "
        f"evaluate-change loop run `{run_id}`, scored on seeds {seeds}. "
        "Not comparable with single-seed rows. Read limitation 12 first.",
        "",
        "| | 5-seed mean ± SE net (pips) | Mean Sharpe | Worst max DD (pips) "
        "| Net-positive seeds | Verdict |",
        "|---|---|---|---|---|---|",
        f"| Agent | {_mean_se(inc)} | {sharpe:.4f} | {_num(worst_dd)} | "
        f"{a['net_positive_seeds']}/{len(inc['seeds'])} | {verdict} |",
        f"| buy-and-hold | {_num(hold['net_pips'])} | {hold['sharpe']:.4f} | "
        f"{_num(hold['max_drawdown_pips'])} | — | — |",
        "```",
    ]


def _caveat() -> list[str]:
    return [
        "## The verdict is optimistic",
        "",
        "Limitation 12: the loop chose each change by reading test results and "
        "kept it only when test improved, so after many iterations the "
        "Incumbent's test numbers, and its Profitable and Safe verdict, partly "
        "reflect selection on the test period's noise. No untouched period "
        "remains to check them. Treat this verdict as an upper estimate.",
    ]


def _cleanup(run_id: str) -> list[str]:
    return [
        "## Cleanup",
        "",
        "Once this PR is merged or closed, drop the rejected iterations' refs "
        "and the run's scoring output from the `main` checkout:",
        "",
        "```sh",
        f"git for-each-ref --format='%(refname)' refs/loop/{run_id}/ "
        "| xargs -n 1 git update-ref -d",
        f"rm -rf data/loop/{run_id}/",
        "```",
    ]


def render(records: list[dict], run_id: str, stop: str) -> str:
    """``report.md`` for a run that stopped for ``stop`` (a StopReason value)."""
    base, inc = records[0], ledger.incumbent(records)
    repo_url = _repo_url(records)
    parts = [
        [f"# Loop report: run {run_id}"],
        _stop(stop),
        _versus(base, inc),
        _criteria(inc),
        _kept(records, repo_url),
        _rejections(records),
        _cost(records),
        _entry(run_id, base, inc),
        _caveat(),
        _cleanup(run_id),
    ]
    return "\n\n".join("\n".join(p) for p in parts) + "\n"


def write(worktree: Path, records: list[dict], run_id: str, stop: str) -> Path:
    """Write ``loop/report.md`` into ``worktree``; returns its relative path."""
    (worktree / PATH).write_text(render(records, run_id, stop))
    return PATH
