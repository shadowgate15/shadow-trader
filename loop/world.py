"""The loop's one external port: every side effect except git.

``run(world, limits)`` reaches the outside only through a :class:`World`. The
real one (:mod:`loop.real_world`) shells out to ``gh``, ``claude`` and ``uv``;
tests pass a scripted fake. Git runs for real in both (see :mod:`loop.git`).
"""

from datetime import datetime
from pathlib import Path
from typing import Protocol

from loop.proposal import Issue
from loop.sessions import Session, SessionResult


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

    def run_session(self, cwd: Path, session: Session) -> SessionResult:
        """Run ``session`` as headless ``claude -p`` with ``cwd`` as its working
        directory, stopping it past ``session.timeout_seconds`` (subtype
        ``timeout``)."""
        ...

    def run_check(self, worktree: Path, check: str, log: Path) -> bool:
        """Run the named check on ``worktree``'s code; whether it passed.

        Checks are named by the reason code their failure rejects with:
        ``tests`` (pytest), ``ruff`` (``ruff check`` and ``ruff format
        --check``) and ``ty`` (``ty check``); ``frozen`` (pytest on
        ``tests/frozen``) rejects with ``frozen_snapshot``. Output goes to
        ``log``.
        """
        ...

    def read_issue(self, number: int) -> Issue | None:
        """Issue ``number`` in this repository, or None if there is none."""
        ...

    def open_issues(self, title_prefix: str, since: datetime) -> list[Issue]:
        """This repository's open issues whose titles start with ``title_prefix``,
        filed by the authenticated ``gh`` user at or after ``since``."""
        ...

    def close_issue(self, number: int, comment: str, label: str) -> None:
        """Label issue ``number`` and close it with ``comment``."""
        ...

    def find_pr(self, branch: str) -> str | None:
        """The URL of a PR (in any state) from ``branch``, or None if none."""
        ...

    def open_draft_pr(self, branch: str, title: str, body_file: Path) -> str:
        """Open a draft PR from ``branch`` (already pushed) to ``main`` with
        ``body_file``'s text as its body; returns the PR's URL."""
        ...

    def score_seed(
        self, worktree: Path, seed: int, out: Path, deadline: datetime | None = None
    ) -> bool:
        """Train and evaluate ``worktree``'s code with ``--seed seed --out out``.

        Leaves ``results.json`` and ``learning_curve.csv`` under ``out``.
        Returns whether both commands succeeded; any still running at
        ``deadline`` is stopped and fails. May run on several threads.
        """
        ...
