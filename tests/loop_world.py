"""A scripted fake world and a real git repo for testing ``loop.run`` (Seam B).

The fake stands in for every side effect except git: it answers preflight's
questions, ticks a clock, and "scores" a seed by writing the ``results.json``
and ``learning_curve.csv`` that ``evaluate`` and ``train`` would have written.
"""

import atexit
import csv
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from loop.proposal import Issue
from loop.sessions import Session, SessionResult

SEEDS = (42, 43, 44, 45, 46)
START = datetime(2026, 12, 4, 15, 30, 0, tzinfo=UTC)
RUN_ID = "20261204-153000"  # what START makes the run id
ME = "loop-user"  # the gh login the loop and its sessions run as

HOLD = {
    "net_pips": -81.9,
    "net_pct": -0.07,
    "sharpe": -0.001,
    "max_drawdown_pips": 900.0,
    "max_drawdown_pct": 0.8,
    "bars": 20000,
    "segments": 40,
    "position_changes": 80,
    "gross_pips": -41.9,
    "spread_cost_pips": 40.0,
}


@dataclass(frozen=True)
class Seed:
    """One seed's scripted test result: the numbers the loop judges."""

    net: float
    sharpe: float = 0.02
    drawdown: float = 400.0
    median_hold: float | None = 12.0
    changes: int = 300
    cost: float = 150.0
    checkpoint: int = 40960
    validation_net: float | None = 55.5


def results(seed: int, s: Seed) -> dict:
    """A ``results.json`` as ``evaluate --seed seed`` writes it."""
    agent = {
        "net_pips": s.net,
        "net_pct": s.net / 1000,
        "sharpe": s.sharpe,
        "max_drawdown_pips": s.drawdown,
        "max_drawdown_pct": s.drawdown / 1000,
        "bars": 20000,
        "segments": 40,
        "position_changes": s.changes,
        "gross_pips": s.net + s.cost,
        "spread_cost_pips": s.cost,
    }
    return {
        "seed": seed,
        "checkpoint": {"kind": "best", "timesteps": s.checkpoint},
        "agent": agent,
        "behaviour": {
            "segments_after_day_one": 30,
            "share_after_day_one": 0.75,
            "median_time_in_position": s.median_hold,
        },
        "buy_and_hold": HOLD,
        "random_baseline": {
            "seed": 42,
            "draws": 20,
            "mean": agent,
            "beat_fraction": {"net": 0.5, "sharpe": 0.5},
        },
        "verdict": {"passed": False, "reasons": []},
    }


def write_learning_curve(path: Path, s: Seed) -> None:
    """A ``learning_curve.csv`` whose selected row holds ``s.validation_net``."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestep", "net_pips", "sharpe", "selected"])
        w.writerow([20480, -10.0, -0.01, False])
        selected = s.validation_net is not None
        net = s.validation_net if selected else -5.0
        w.writerow([s.checkpoint, net, 0.01, selected])


# Five seeds that are Profitable and Safe against HOLD: mean 1000, SD ~79.
PASSING = {42: Seed(1000.0), 43: Seed(900.0), 44: Seed(1100.0)} | {
    45: Seed(950.0),
    46: Seed(1050.0),
}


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


def proposal(lever: str = "Observation", skip: str | None = None) -> str:
    """An issue body with the 8 section headings (less ``skip``)."""
    parts = []
    for name in SECTIONS:
        if name == skip:
            continue
        text = f"{lever}\nwidens the Window" if name == "Lever" else f"{name} text"
        parts.append(f"## {name}\n\n{text}\n")
    return "\n".join(parts)


@dataclass(frozen=True)
class Iter:
    """One iteration's script: what each session does and which checks fail.

    Scores for the iteration come from ``FakeWorld.scores`` as for the baseline.
    """

    diagnose: str = "success"  # the session's result subtype, or "timeout"
    no_further_change: str | None = None  # diagnose's reason, when it proposes none
    title: str | None = None  # default "Iteration N: widen the Window"
    body: str | None = None  # default proposal()
    issue_exists: bool = True
    implement: str = "success"
    commits: int = 1
    dirty: bool = False
    failing: frozenset[str] = frozenset()  # check names that fail
    train_error: bool = False  # seed 44 fails to train
    # #256's frozen-rule breaches:
    frozen_commit: str | None = None  # implement also commits this path
    edit_frozen: bool = False  # pytest rewrites a file under tests/frozen/
    touch_bars: bool = False  # implement adds a file to the shared data/bars
    hold_drift: bool = False  # seed 45's buy-and-hold differs from the baseline's
    slow: bool = False  # scoring takes an hour


def issue_number(n: int) -> int:
    return 100 + n


@dataclass
class FakeWorld:
    """Scripted side effects. ``scores`` maps an iteration to its seeds' results
    and ``iterations`` scripts each iteration's sessions and checks."""

    scores: dict[int, dict[int, Seed]]
    iterations: dict[int, Iter] = field(default_factory=dict)
    gh_ok: bool = True
    claude_ok: bool = True
    deny_wins: bool = True
    tick: timedelta = timedelta(seconds=1)
    clock: datetime = START
    scored: list[tuple[int, int, Path, Path]] = field(default_factory=list)
    sessions: list[tuple[Path, Session]] = field(default_factory=list)
    checks: list[tuple[int, str]] = field(default_factory=list)
    issues: dict[int, Issue] = field(default_factory=dict)
    closed: list[tuple[int, str, str]] = field(default_factory=list)
    prs: list[tuple[str, str, str]] = field(default_factory=list)  # #257
    filed: dict[int, tuple[str, datetime]] = field(default_factory=dict)  # by, at
    n: int = 0  # the iteration the last diagnose session was for

    def now(self) -> datetime:
        t = self.clock
        self.clock += self.tick
        return t

    def gh_authenticated(self) -> bool:
        return self.gh_ok

    def claude_available(self) -> bool:
        return self.claude_ok

    def score_seed(
        self, worktree: Path, seed: int, out: Path, deadline: datetime | None = None
    ) -> bool:
        iteration = int(out.parent.name.removeprefix("iter-"))
        self.scored.append((iteration, seed, worktree, out))
        script = self.iterations.get(iteration, Iter())
        if script.slow and seed == 42:
            self.clock += timedelta(hours=1)
        if script.train_error and seed == 44:
            return False
        s = self.scores[iteration][seed]
        out.mkdir(parents=True, exist_ok=True)
        r = results(seed, s)
        if script.hold_drift and seed == 45:
            r["buy_and_hold"] = HOLD | {"net_pips": HOLD["net_pips"] + 0.01}
        (out / "results.json").write_text(json.dumps(r, indent=2))
        write_learning_curve(out / "learning_curve.csv", s)
        (out / "ppo_eurusd.zip").write_bytes(b"model")
        (out / "ppo_eurusd_best.zip").write_bytes(b"best model")
        (out / "test_viewer.html").write_text("<html></html>")
        return True

    def run_session(self, cwd: Path, session: Session) -> SessionResult:
        self.sessions.append((cwd, session))
        if session.name == "probe":
            denied = [{"tool_name": "Bash", "tool_input": {"command": PROBE_CMD}}]
            return SessionResult(
                "success", 0.01, 2, None, tuple(denied if self.deny_wins else ())
            )
        if session.name == "diagnose":
            self.n += 1
            return self._diagnose(cwd, self.iterations.get(self.n, Iter()))
        return self._implement(cwd, self.iterations.get(self.n, Iter()))

    def _diagnose(self, cwd: Path, script: Iter) -> SessionResult:
        if script.diagnose != "success":
            return SessionResult(script.diagnose, 1.5, 60)
        if script.no_further_change is not None:
            out = {"no_further_change": True, "reason": script.no_further_change}
            return SessionResult("success", 2.0, 30, out)
        number = issue_number(self.n)
        if script.issue_exists:
            title = script.title or f"Iteration {self.n}: widen the Window"
            body = proposal() if script.body is None else script.body
            self.file_issue(number, title, body)
        return SessionResult("success", 2.0, 30, {"issue": number})

    def file_issue(
        self,
        number: int,
        title: str,
        body: str = "",
        author: str = ME,
        created: datetime | None = None,
    ) -> None:
        """An issue on GitHub, filed by ``author`` at ``created`` (default now)."""
        url = f"https://github.com/o/r/issues/{number}"
        self.issues[number] = Issue(number, url, title, body)
        self.filed[number] = (author, self.clock if created is None else created)

    def _implement(self, cwd: Path, script: Iter) -> SessionResult:
        for k in range(script.commits):
            path = cwd / "src" / f"change_{self.n}_{k}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"WINDOW = {self.n}\n")
            git(cwd, "add", str(path))
            git(cwd, "commit", "-q", "-m", f"feat: iteration {self.n} change {k}")
        if script.frozen_commit is not None:
            path = cwd / script.frozen_commit
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# out of bounds\n")
            git(cwd, "add", "-f", str(path))
            git(cwd, "commit", "-q", "-m", f"feat: iteration {self.n} frozen edit")
        if script.touch_bars:
            bars = cwd.parents[2] / "data" / "bars"  # the main checkout's
            bars.mkdir(parents=True, exist_ok=True)
            (bars / "extra.csv").write_text("time,open\n")
        if script.dirty:
            (cwd / "stray.txt").write_text("left behind\n")
        return SessionResult(script.implement, 9.0, 120)

    def run_check(self, worktree: Path, check: str, log: Path) -> bool:
        self.checks.append((self.n, check))
        script = self.iterations.get(self.n, Iter())
        if script.edit_frozen and check == "tests":
            (worktree / "tests" / "frozen" / "test_rules.py").write_text("# gutted\n")
        return check not in script.failing

    def read_issue(self, number: int) -> Issue | None:
        return self.issues.get(number)

    def open_issues(self, title_prefix: str, since: datetime) -> list[Issue]:
        shut = {number for number, _, _ in self.closed}
        return [
            i
            for n, i in self.issues.items()
            if n not in shut
            and i.title.startswith(title_prefix)
            and self.filed[n][0] == ME
            and self.filed[n][1] >= since
        ]

    def close_issue(self, number: int, comment: str, label: str) -> None:
        self.closed.append((number, comment, label))

    def find_pr(self, branch: str) -> str | None:
        found = [k for k, (b, _, _) in enumerate(self.prs, 1) if b == branch]
        return f"https://github.com/o/r/pull/{found[0]}" if found else None

    def open_draft_pr(self, branch: str, title: str, body_file: Path) -> str:
        self.prs.append((branch, title, body_file.read_text()))
        return f"https://github.com/o/r/pull/{len(self.prs)}"


PROBE_CMD = "echo loop-deny-probe"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


# Git reads only this config, so the user's settings never leak in. The [core],
# [gc], [maintenance] and [init] sections are for speed only: no fsync, no
# background housekeeping, no hook samples copied into new repos.
GITCONFIG = """\
[user]
\tname = Loop Test
\temail = loop@example.com
[commit]
\tgpgsign = false
[core]
\tfsync = none
[gc]
\tauto = 0
[maintenance]
\tauto = false
[init]
\ttemplateDir = {empty}
"""

_template: Path | None = None  # a pristine origin.git and repo, built once


def _repo_template() -> Path:
    """Build ``origin.git`` and ``repo`` once per test process to copy from."""
    global _template
    if _template is None:
        root = Path(tempfile.mkdtemp(prefix="loop-repo-"))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        (root / "empty").mkdir()
        (root / "gitconfig").write_text(GITCONFIG.format(empty=root / "empty"))
        env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": str(root / "gitconfig"),
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        origin, repo = root / "origin.git", root / "repo"
        subprocess.run(
            ["git", "init", "-q", "--bare", "-b", "main", str(origin)],
            check=True,
            env=env,
        )
        repo.mkdir()
        (repo / ".gitignore").write_text(".claude/worktrees\ndata/\n")
        (repo / "README.md").write_text("shadow trader\n")
        for args in (
            ("init", "-q", "-b", "main"),
            ("add", "."),
            ("commit", "-q", "-m", "initial"),
            ("remote", "add", "origin", str(origin)),
            ("push", "-q", "origin", "main"),
        ):
            subprocess.run(["git", *args], cwd=repo, check=True, env=env)
        _template = root
    return _template


def make_repo(tmp: Path, monkeypatch) -> Path:
    """A ``main`` checkout with a bare ``origin``, ignoring as the real repo does.

    Copied from a template built once, then pointed at its own ``origin``.
    """
    template = _repo_template()
    (tmp / "empty").mkdir()
    (tmp / "gitconfig").write_text(GITCONFIG.format(empty=tmp / "empty"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    origin, repo = tmp / "origin.git", tmp / "repo"
    shutil.copytree(template / "origin.git", origin, symlinks=True)
    shutil.copytree(template / "repo", repo, symlinks=True)
    config = repo / ".git" / "config"
    config.write_text(
        config.read_text().replace(str(template / "origin.git"), str(origin))
    )
    return repo
