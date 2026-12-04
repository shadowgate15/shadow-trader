"""The Ledger: ``loop/ledger.jsonl`` (one record per iteration, 0 the baseline)
and ``loop/ledger.md``, regenerated from the JSONL for the diagnose session.

A record is plain JSON:

- identity: ``n``, ``issue`` (``{number, url, title}`` or null), ``lever``,
  ``started``, ``ended`` (ISO timestamps);
- code: ``incumbent_before`` and ``commit``;
- ``seeds``: one :class:`~loop.judge.SeedResult` each, as a dict;
- ``aggregate``: ``mean``, ``sd``, ``se``, ``net_positive_seeds``, ``delta``,
  ``threshold`` (the last two null on the baseline);
- outcome: ``outcome`` (``baseline``, ``kept``, ``rejected``, ``failed``),
  ``reason`` (a reason code, or null) and ``detail`` (what went wrong, or null);
- ``criteria``: ``{"P1": {passed, value, threshold, rule}, ...}``, plus
  ``profitable`` and ``safe``;
- ``buy_and_hold``: its ``results.json`` scores, in record 0 only;
- cost: ``wall_time`` (seconds per phase: ``diagnose``, ``implement``,
  ``checks``, ``score``) and ``sessions`` (``{name, subtype, usd, turns,
  seconds}`` each).

An iteration that failed before scoring has ``seeds`` empty and ``aggregate``,
``criteria``, ``profitable`` and ``safe`` null; ``commit`` is null if it made
no commit.
"""

import json
import math
from pathlib import Path

from loop.judge import PROFITABLE, SAFE

DIR = Path("loop")
JSONL = DIR / "ledger.jsonl"
MARKDOWN = DIR / "ledger.md"
FULL_BLOCKS = 3  # iterations after the Incumbent that get full per-seed blocks


def read(worktree: Path) -> list[dict]:
    path = worktree / JSONL
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def append(worktree: Path, record: dict, run_id: str) -> list[Path]:
    """Append ``record`` and regenerate ``ledger.md``; returns both paths."""
    path = worktree / JSONL
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
    (worktree / MARKDOWN).write_text(render(read(worktree), run_id))
    return [JSONL, MARKDOWN]


def incumbent(records: list[dict]) -> dict:
    """The latest record whose code was kept (the baseline counts)."""
    return next(r for r in reversed(records) if r["outcome"] in ("baseline", "kept"))


def _num(x: float | None, places: int = 1) -> str:
    return "—" if x is None else f"{x:,.{places}f}"


def _mean_se(r: dict) -> str:
    a = r["aggregate"]
    return "—" if a is None else f"{_num(a['mean'])} ± {_num(a['se'])}"


def _delta(r: dict) -> str:
    return "—" if r["aggregate"] is None else _num(r["aggregate"]["delta"])


def _title(r: dict) -> str:
    issue = r["issue"]
    if issue is None:
        return "baseline" if r["n"] == 0 else "—"
    return f"[#{issue['number']} {issue['title']}]({issue['url']})"


def _outcome(r: dict) -> str:
    return r["outcome"] if r["reason"] is None else f"{r['outcome']} ({r['reason']})"


def _failed(r: dict, names: tuple[str, ...]) -> str:
    if r["criteria"] is None:
        return "—"
    failed = [k for k in names if not r["criteria"][k]["passed"]]
    return ", ".join(failed) or "none"


def _header(records: list[dict], run_id: str) -> list[str]:
    inc = incumbent(records)
    hold = records[0]["buy_and_hold"]
    keep = 2 * math.sqrt(2) * inc["aggregate"]["se"]
    return [
        f"# Loop ledger: run {run_id}",
        "",
        f"- **Incumbent:** iteration {inc['n']} ({_title(inc)}) at "
        f"`{inc['commit'][:7]}`, test net {_mean_se(inc)} pips "
        f"(mean ± SE over {len(inc['seeds'])} seeds); "
        f"Profitable: {'yes' if inc['profitable'] else 'no'} "
        f"(failed: {_failed(inc, PROFITABLE)}), "
        f"Safe: {'yes' if inc['safe'] else 'no'} (failed: {_failed(inc, SAFE)})",
        "- **Keep threshold:** a change is kept when its mean net beats the "
        "Incumbent's by more than 2·√(SE_new² + SE_inc²): "
        f"about +{_num(keep)} pips if its SE matches the Incumbent's",
        f"- **Buy-and-hold:** net {_num(hold['net_pips'])} pips, "
        f"Sharpe {hold['sharpe']:.4f}, "
        f"max drawdown {_num(hold['max_drawdown_pips'])} pips",
    ]


def _index(records: list[dict]) -> list[str]:
    lines = [
        "## Iterations",
        "",
        "| N | Lever | Proposal | Outcome | Mean ± SE | Delta | Failed Safe |",
        "| - | - | - | - | - | - | - |",
    ]
    for r in records:
        lines.append(
            f"| {r['n']} | {r['lever'] or '—'} | {_title(r)} | {_outcome(r)} | "
            f"{_mean_se(r)} | {_delta(r)} | "
            f"{_failed(r, SAFE)} |"
        )
    return lines


def _block(r: dict, role: str) -> list[str]:
    commit = "No commit" if r["commit"] is None else f"Commit `{r['commit'][:7]}`"
    lines = [
        f"### Iteration {r['n']}: {_title(r)} ({role})",
        "",
        f"{commit}. {_outcome(r)}.",
        "",
    ]
    if r.get("detail"):
        lines += [r["detail"], ""]
    if r["aggregate"] is None:
        return [*lines, "Not scored.", ""]
    lines += [
        "| Seed | Net | Sharpe | Max DD | Changes | Gross | Spread cost "
        "| (a) | (b) | (c) | Checkpoint | Validation net |",
        "| - | - | - | - | - | - | - | - | - | - | - | - |",
    ]
    for s in r["seeds"]:
        share = s["share_after_day_one"]
        lines.append(
            f"| {s['seed']} | {_num(s['net_pips'])} | {s['sharpe']:.4f} | "
            f"{_num(s['max_drawdown_pips'])} | {s['position_changes']} | "
            f"{_num(s['gross_pips'])} | {_num(s['spread_cost_pips'])} | "
            f"{s['segments_after_day_one']} | "
            f"{'—' if share is None else f'{share:.1%}'} | "
            f"{_num(s['median_time_in_position'])} | "
            f"{s['checkpoint_kind']} @ {s['checkpoint_timesteps']:,} | "
            f"{_num(s['validation_net_pips'])} |"
        )
    a = r["aggregate"]
    lines += [
        "",
        f"Mean {_num(a['mean'])}, SD {_num(a['sd'])}, SE {_num(a['se'])}, "
        f"net-positive seeds {a['net_positive_seeds']}/{len(r['seeds'])}.",
        "",
    ]
    for name, c in r["criteria"].items():
        verdict = "pass" if c["passed"] else "FAIL"
        lines.append(
            f"- {name} {verdict}: {c['rule']} "
            f"({_num(c['value'], 4)} vs {_num(c['threshold'], 4)})"
        )
    return [*lines, ""]


def render(records: list[dict], run_id: str) -> str:
    """``ledger.md``: header, one line per iteration, and full per-seed blocks
    for the Incumbent and the last few iterations."""
    inc = incumbent(records)
    recent = [r for r in records[-FULL_BLOCKS:] if r is not inc]
    lines = [*_header(records, run_id), "", *_index(records), "", "## Per-seed"]
    lines += ["", *_block(inc, "Incumbent")]
    for r in recent:
        lines += _block(r, "recent")
    return "\n".join(lines).rstrip() + "\n"
