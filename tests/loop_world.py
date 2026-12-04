"""A scripted fake world and a real git repo for testing ``loop.run`` (Seam B).

The fake stands in for every side effect except git: it answers preflight's
questions, ticks a clock, and "scores" a seed by writing the ``results.json``
and ``learning_curve.csv`` that ``evaluate`` and ``train`` would have written.
"""

import csv
import json
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

SEEDS = (42, 43, 44, 45, 46)
START = datetime(2026, 12, 4, 15, 30, 0, tzinfo=UTC)
RUN_ID = "20261204-153000"  # what START makes the run id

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


@dataclass
class FakeWorld:
    """Scripted side effects. ``scores`` maps an iteration to its seeds' results."""

    scores: dict[int, dict[int, Seed]]
    gh_ok: bool = True
    claude_ok: bool = True
    tick: timedelta = timedelta(seconds=1)
    clock: datetime = START
    scored: list[tuple[int, int, Path, Path]] = field(default_factory=list)

    def now(self) -> datetime:
        t = self.clock
        self.clock += self.tick
        return t

    def gh_authenticated(self) -> bool:
        return self.gh_ok

    def claude_available(self) -> bool:
        return self.claude_ok

    def score_seed(self, worktree: Path, seed: int, out: Path) -> bool:
        iteration = int(out.parent.name.removeprefix("iter-"))
        self.scored.append((iteration, seed, worktree, out))
        s = self.scores[iteration][seed]
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(results(seed, s), indent=2))
        write_learning_curve(out / "learning_curve.csv", s)
        return True


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def make_repo(tmp: Path, monkeypatch) -> Path:
    """A ``main`` checkout with a bare ``origin``, ignoring as the real repo does.

    Git reads only a throwaway config, so the user's settings never leak in.
    """
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    (tmp / "gitconfig").write_text(
        "[user]\n\tname = Loop Test\n\temail = loop@example.com\n"
        "[commit]\n\tgpgsign = false\n"
    )
    origin = tmp / "origin.git"
    subprocess.run(
        ["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True
    )
    repo = tmp / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / ".gitignore").write_text(".claude/worktrees\ndata/\n")
    (repo / "README.md").write_text("shadow trader\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "initial")
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-q", "origin", "main")
    return repo
