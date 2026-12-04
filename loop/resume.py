"""``--resume <run-id>``: pick an interrupted run back up.

The last Ledger record on the loop branch (or the final report that follows it)
is the only authority. Anything after it is an abandoned attempt at the next
iteration: it is reset away, its ``data/loop`` directory deleted and its open
issue closed, so it uses no iteration and counts as no rejection. The caller
then reruns that iteration from diagnose, or the baseline when there is no
record 0 yet.
"""

import shutil
import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from loop import git, ledger, proposal, report
from loop.world import World

ABANDONED = (
    "**Loop verdict: abandoned (interrupted).**\n\n"
    "The run stopped part-way through this iteration. `--resume` discards the "
    "attempt and restarts the iteration from diagnose under a new issue; it "
    "counts as no iteration and no rejection."
)


class ResumeError(Exception):
    """There is no run by that id to resume."""


def _checkout(repo: Path, worktree: Path, branch: str) -> None:
    """Make sure ``branch`` is checked out at ``worktree``."""
    if worktree.exists():
        return
    try:
        git.rev(repo, f"refs/heads/{branch}")
    except subprocess.CalledProcessError as e:
        raise ResumeError(f"there is no run to resume: no branch {branch}") from e
    git.git(repo, "worktree", "prune")
    worktree.parent.mkdir(parents=True, exist_ok=True)
    git.git(repo, "worktree", "add", "-q", str(worktree), branch)


def restart(
    world: World,
    repo: Path,
    worktree: Path,
    branch: str,
    iter_dir: Callable[[int], Path],
) -> list[dict]:
    """Discard everything after the last Ledger record on ``branch`` and return
    the records; an empty list means the baseline must run again."""
    _checkout(repo, worktree, branch)
    # the final report is committed only after the last record, so a run that
    # already stopped keeps it
    paths = (str(ledger.JSONL), str(report.PATH))
    last = git.git(worktree, "rev-list", "-1", "HEAD", "--", *paths)
    git.reset_hard(worktree, last or "HEAD")
    records = ledger.read(worktree)
    if records:
        # the ledger commit may not have reached origin before the crash
        git.push(worktree, branch)
    n = records[-1]["n"] + 1 if records else 0
    shutil.rmtree(iter_dir(n), ignore_errors=True)
    if n:
        # only this attempt's issue: filed by us (the sessions run as our gh
        # login) after the last record, so no other run's or hand-made issue
        since = datetime.fromisoformat(records[-1]["ended"])
        for issue in world.open_issues(f"Iteration {n}:", since):
            world.close_issue(issue.number, ABANDONED, proposal.LABEL)
    return records
