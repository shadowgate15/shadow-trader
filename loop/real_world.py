"""The real :class:`~loop.world.World`: ``gh``, ``claude`` and ``uv`` subprocesses."""

import shutil
import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path


class RealWorld:
    """Side effects on this machine, run from the ``main`` checkout at ``repo``.

    Scoring runs the worktree's code (``uv run --project <worktree>``) with the
    checkout as working directory, so every run reads the shared ``data/bars``.
    """

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self._synced: set[Path] = set()
        self._sync_lock = threading.Lock()

    def now(self) -> datetime:
        return datetime.now(UTC)

    def gh_authenticated(self) -> bool:
        try:
            done = subprocess.run(["gh", "auth", "status"], capture_output=True)
        except FileNotFoundError:
            return False
        return done.returncode == 0

    def claude_available(self) -> bool:
        return shutil.which("claude") is not None

    def _sync(self, worktree: Path) -> None:
        """Build the worktree's environment once, before parallel runs share it."""
        with self._sync_lock:
            if worktree not in self._synced:
                subprocess.run(
                    ["uv", "sync", "--frozen", "--project", str(worktree)],
                    cwd=self.repo,
                    check=True,
                    capture_output=True,
                )
                self._synced.add(worktree)

    def score_seed(self, worktree: Path, seed: int, out: Path) -> bool:
        self._sync(worktree)
        out.mkdir(parents=True, exist_ok=True)
        for command in ("train", "evaluate"):
            with (out / f"{command}.log").open("w") as log:
                done = subprocess.run(
                    [
                        *("uv", "run", "--frozen", "--project", str(worktree)),
                        *("shadow-trader", command),
                        *("--seed", str(seed), "--out", str(out)),
                    ],
                    cwd=self.repo,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if done.returncode != 0:
                return False
        return True
