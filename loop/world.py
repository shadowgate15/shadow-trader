"""The loop's one external port: every side effect except git.

``run(world, limits)`` reaches the outside only through a :class:`World`. The
real one (:mod:`loop.real_world`) shells out to ``gh``, ``claude`` and ``uv``;
tests pass a scripted fake. Git runs for real in both (see :mod:`loop.git`).

Later tickets add the diagnose and implement sessions, issue reads and closes,
and the checks (pytest, ruff, ty) here.
"""

from datetime import datetime
from pathlib import Path
from typing import Protocol


class World(Protocol):
    def now(self) -> datetime:
        """The current time, timezone-aware."""
        ...

    def gh_authenticated(self) -> bool:
        """Whether ``gh`` is logged in."""
        ...

    def claude_available(self) -> bool:
        """Whether ``claude`` is on PATH."""
        ...

    def score_seed(self, worktree: Path, seed: int, out: Path) -> bool:
        """Train and evaluate ``worktree``'s code with ``--seed seed --out out``.

        Leaves ``results.json`` and ``learning_curve.csv`` under ``out``.
        Returns whether both commands succeeded. May run on several threads.
        """
        ...
