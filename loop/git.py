"""The real git operations the loop runs (git is never behind the world port)."""

import subprocess
from pathlib import Path


def git(cwd: Path, *args: str) -> str:
    """Run ``git args`` in ``cwd`` and return its stdout, raising on failure."""
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise subprocess.CalledProcessError(
            done.returncode, ["git", *args], done.stdout, done.stderr
        )
    return done.stdout.strip()


def is_clean(repo: Path) -> bool:
    """No staged, unstaged or untracked change (ignored files don't count)."""
    return git(repo, "status", "--porcelain") == ""


def rev(repo: Path, name: str = "HEAD") -> str:
    """The full commit id ``name`` points at."""
    return git(repo, "rev-parse", "--verify", f"{name}^{{commit}}")


def add_worktree(repo: Path, path: Path, branch: str, start: str) -> None:
    """Cut ``branch`` from ``start`` and check it out in a new worktree at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "-b", branch, str(path), start)


def commit(worktree: Path, paths: list[Path], message: str) -> str:
    """Stage ``paths`` and commit them; returns the new commit id."""
    git(worktree, "add", "--", *(str(p) for p in paths))
    git(worktree, "commit", "-q", "-m", message)
    return rev(worktree)


def push(worktree: Path, branch: str) -> None:
    """Push ``branch`` to ``origin``, tracking it."""
    git(worktree, "push", "-q", "-u", "origin", branch)


def commits_since(worktree: Path, base: str) -> list[str]:
    """The commits on ``HEAD`` after ``base``, oldest first."""
    out = git(worktree, "rev-list", "--reverse", f"{base}..HEAD")
    return out.splitlines()


def touched_paths(worktree: Path, base: str) -> list[str]:
    """Every path a commit on ``HEAD`` after ``base`` added, changed, deleted or
    renamed (both names), sorted."""
    log = ("log", "--no-renames", "--name-only", "--format=", f"{base}..HEAD")
    return sorted({line for line in git(worktree, *log).splitlines() if line})


def set_ref(repo: Path, ref: str, commit: str) -> None:
    """Point ``ref`` (e.g. ``refs/loop/<run-id>/iter-3``) at ``commit``."""
    git(repo, "update-ref", ref, commit)


def reset_hard(worktree: Path, commit: str) -> None:
    """Move the checked-out branch to ``commit`` and drop every change and
    untracked file (ignored files stay)."""
    git(worktree, "reset", "-q", "--hard", commit)
    git(worktree, "clean", "-q", "-fd")
