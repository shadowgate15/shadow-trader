"""The real :class:`~loop.world.World`: ``gh``, ``claude`` and ``uv`` subprocesses."""

import json
import os
import shutil
import signal
import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path

from loop.proposal import Issue
from loop.sessions import TIMEOUT, Session, SessionResult

# Every session's fixed flags: JSON output, nobody to approve anything, the
# user's login, skills and CLAUDE.md, and no claude.ai MCP connectors.
SESSION_FLAGS = (
    *("--output-format", "json"),
    *("--permission-mode", "dontAsk"),
    *("--permission-prompts", "none"),
    *("--setting-sources", "user,project"),
    "--strict-mcp-config",
)
# How long a timed-out session gets to end its turn after SIGINT.
INTERRUPT_GRACE_SECONDS = 30

# Each check's commands, run with ``uv run`` in the worktree, in order.
CHECK_COMMANDS = {
    "tests": (("pytest", "-q"),),
    "ruff": (("ruff", "check"), ("ruff", "format", "--check")),
    "ty": (("ty", "check"),),
    "frozen": (("pytest", "-q", "tests/frozen"),),
}
ISSUE_FIELDS = "number,url,title,body"
LABEL_COLOR = "BFD4F2"


def session_argv(session: Session) -> list[str]:
    """``claude -p`` with the prompt first: the tool lists take many values."""
    argv = [
        *("claude", "-p", session.prompt),
        *SESSION_FLAGS,
        *("--model", session.model),
        *("--effort", session.effort),
        *("--max-turns", str(session.max_turns)),
        *("--max-budget-usd", str(session.max_budget_usd)),
        *("--allowedTools", *session.allow),
        *("--disallowedTools", *session.deny),
    ]
    if session.json_schema is not None:
        argv += ["--json-schema", json.dumps(session.json_schema)]
    return argv


def _result(stdout: str) -> SessionResult:
    try:
        r = json.loads(stdout)
    except json.JSONDecodeError:
        return SessionResult("error_unreadable_output")
    if not isinstance(r, dict) or "subtype" not in r:
        return SessionResult("error_unreadable_output")
    return SessionResult(
        subtype=r["subtype"],
        cost_usd=float(r.get("total_cost_usd") or 0.0),
        turns=int(r.get("num_turns") or 0),
        structured_output=r.get("structured_output"),
        permission_denials=tuple(r.get("permission_denials") or ()),
    )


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

    def run_session(self, cwd: Path, session: Session) -> SessionResult:
        proc = subprocess.Popen(
            session_argv(session),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=session.timeout_seconds)
            result = _result(stdout)
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGINT)  # lets the turn end cleanly
            try:
                stdout, stderr = proc.communicate(timeout=INTERRUPT_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
            result = SessionResult(TIMEOUT, *_cost(stdout))
        if session.log is not None:
            session.log.parent.mkdir(parents=True, exist_ok=True)
            session.log.write_text(stdout or "")
            session.log.with_suffix(".stderr.log").write_text(stderr or "")
        return result

    def _sync(
        self, worktree: Path, deadline: datetime | None = None
    ) -> subprocess.CompletedProcess | None:
        """Build the worktree's environment once, before parallel runs share it.

        Returns the failed sync, or None once the environment is built.
        """
        with self._sync_lock:
            if worktree not in self._synced:
                argv = ["uv", "sync", "--frozen", "--project", str(worktree)]
                try:
                    done = subprocess.run(
                        argv,
                        cwd=self.repo,
                        capture_output=True,
                        text=True,
                        timeout=_remaining(deadline),
                    )
                except subprocess.TimeoutExpired:
                    return subprocess.CompletedProcess(argv, -1, "", "timed out\n")
                if done.returncode != 0:
                    return done
                self._synced.add(worktree)
        return None

    def run_check(self, worktree: Path, check: str, log: Path) -> bool:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as f:
            failed = self._sync(worktree)
            if failed is not None:
                f.write(failed.stdout + failed.stderr)
                return False
            for command in CHECK_COMMANDS[check]:
                argv = ["uv", "run", "--frozen", "--project", str(worktree), *command]
                f.write(f"$ {' '.join(argv)}\n")
                f.flush()
                done = subprocess.run(
                    argv, cwd=worktree, stdout=f, stderr=subprocess.STDOUT
                )
                if done.returncode != 0:
                    return False
        return True

    def read_issue(self, number: int) -> Issue | None:
        done = subprocess.run(
            ["gh", "issue", "view", str(number), "--json", ISSUE_FIELDS],
            cwd=self.repo,
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            return None
        r = json.loads(done.stdout)
        return Issue(r["number"], r["url"], r["title"], r["body"])

    def open_issues(self, title_prefix: str, since: datetime) -> list[Issue]:
        done = subprocess.run(
            [
                *("gh", "issue", "list", "--state", "open", "--author", "@me"),
                *("--search", f'"{title_prefix}" in:title'),
                *("--json", f"{ISSUE_FIELDS},createdAt", "--limit", "100"),
            ],
            cwd=self.repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return [
            Issue(r["number"], r["url"], r["title"], r["body"])
            for r in json.loads(done.stdout)
            if r["title"].startswith(title_prefix)
            and datetime.fromisoformat(r["createdAt"]) >= since
        ]

    def close_issue(self, number: int, comment: str, label: str) -> None:
        for argv in (
            [
                *("gh", "label", "create", label, "--force"),
                *("--color", LABEL_COLOR),
                *("--description", "An evaluate-change loop iteration's Proposal"),
            ],
            ["gh", "issue", "edit", str(number), "--add-label", label],
            ["gh", "issue", "close", str(number), "--comment", comment],
        ):
            subprocess.run(argv, cwd=self.repo, check=True, capture_output=True)

    def find_pr(self, branch: str) -> str | None:
        done = subprocess.run(
            [
                *("gh", "pr", "list", "--head", branch, "--state", "all"),
                *("--json", "url", "--limit", "1"),
            ],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        )
        found = json.loads(done.stdout)
        return found[0]["url"] if found else None

    def open_draft_pr(self, branch: str, title: str, body_file: Path) -> str:
        done = subprocess.run(
            [
                *("gh", "pr", "create", "--draft", "--base", "main"),
                *("--head", branch, "--title", title, "--body-file", str(body_file)),
            ],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return done.stdout.strip()

    def score_seed(
        self, worktree: Path, seed: int, out: Path, deadline: datetime | None = None
    ) -> bool:
        out.mkdir(parents=True, exist_ok=True)
        failed = self._sync(worktree, deadline)
        if failed is not None:
            (out / "sync.log").write_text(failed.stdout + failed.stderr)
            return False
        for command in ("train", "evaluate"):
            with (out / f"{command}.log").open("w") as log:
                proc = subprocess.Popen(
                    [
                        *("uv", "run", "--frozen", "--project", str(worktree)),
                        *("shadow-trader", command),
                        *("--seed", str(seed), "--out", str(out)),
                    ],
                    cwd=self.repo,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # so a timeout stops its children too
                )
                try:
                    code = proc.wait(timeout=_remaining(deadline))
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    log.write(f"\nstopped: past the scoring deadline {deadline}\n")
                    return False
            if code != 0:
                return False
        return True


def _remaining(deadline: datetime | None) -> float | None:
    """Seconds until ``deadline`` (at least 0), or None for no deadline."""
    if deadline is None:
        return None
    return max(0.0, (deadline - datetime.now(UTC)).total_seconds())


def _cost(stdout: str | None) -> tuple[float, int]:
    """The cost and turns an interrupted session still reported, if any."""
    r = _result(stdout or "")
    return r.cost_usd, r.turns
