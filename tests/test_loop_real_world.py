"""The real world's adapters, against stand-in ``claude``, ``gh`` and ``uv``
executables on PATH that record how they were called (no real session runs)."""

import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from loop import sessions
from loop.proposal import Issue
from loop.real_world import RealWorld

FAKE = f"""#!{sys.executable}
import json, os, pathlib, sys, time
d = pathlib.Path(os.environ["FAKE_DIR"])
name = pathlib.Path(sys.argv[0]).name
with (d / "calls.jsonl").open("a") as f:
    call = {{"name": name, "argv": sys.argv[1:], "cwd": os.getcwd()}}
    f.write(json.dumps(call) + "\\n")
if (d / f"{{name}}.sleep").exists():
    time.sleep(float((d / f"{{name}}.sleep").read_text()))
if (d / f"{{name}}.out").exists():
    sys.stdout.write((d / f"{{name}}.out").read_text())
code = d / f"{{name}}.code"
sys.exit(int(code.read_text()) if code.exists() else 0)
"""


class Bin:
    def __init__(self, path: Path) -> None:
        self.path = path

    def respond(self, name: str, out: str = "", code: int = 0) -> None:
        (self.path / f"{name}.out").write_text(out)
        (self.path / f"{name}.code").write_text(str(code))

    def sleep(self, name: str, seconds: float) -> None:
        (self.path / f"{name}.sleep").write_text(str(seconds))

    def calls(self, name: str) -> list[dict]:
        path = self.path / "calls.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        return [c for c in map(json.loads, lines) if c["name"] == name]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("claude", "gh", "uv"):
        (bin_dir / name).write_text(FAKE)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("FAKE_DIR", str(bin_dir))
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    return Bin(bin_dir)


def result(subtype="success", **extra) -> str:
    return json.dumps(
        {
            "type": "result",
            "subtype": subtype,
            "is_error": subtype != "success",
            "num_turns": 7,
            "total_cost_usd": 1.25,
            "permission_denials": [],
            **extra,
        }
    )


def values(argv: list[str], flag: str) -> list[str]:
    """The arguments after ``flag`` up to the next flag."""
    i = argv.index(flag) + 1
    out = []
    while i < len(argv) and not argv[i].startswith("--"):
        out.append(argv[i])
        i += 1
    return out


def test_a_diagnose_session_runs_claude_p_with_the_specs_flags(fake, tmp_path):
    fake.respond("claude", result(structured_output={"issue": 101}))
    log = tmp_path / "iter-001" / "diagnose.json"
    session = sessions.diagnose(1, "20261204-153000", log)
    got = RealWorld(tmp_path).run_session(tmp_path, session)
    assert got == sessions.SessionResult("success", 1.25, 7, {"issue": 101}, ())
    [call] = fake.calls("claude")
    argv = call["argv"]
    assert call["cwd"] == str(tmp_path.resolve())
    assert argv[:2] == ["-p", session.prompt]
    assert values(argv, "--output-format") == ["json"]
    assert values(argv, "--model") == ["claude-opus-5-5"]
    assert values(argv, "--effort") == [session.effort]
    assert values(argv, "--max-turns") == ["60"]
    assert values(argv, "--max-budget-usd") == ["5.0"]
    assert values(argv, "--permission-mode") == ["dontAsk"]
    assert values(argv, "--permission-prompts") == ["none"]
    assert values(argv, "--setting-sources") == ["user,project"]
    assert "--strict-mcp-config" in argv
    assert values(argv, "--allowedTools") == list(session.allow)
    assert values(argv, "--disallowedTools") == list(session.deny)
    assert json.loads(values(argv, "--json-schema")[0]) == session.json_schema
    assert json.loads(log.read_text())["subtype"] == "success"


def test_implement_has_no_schema_and_a_failed_result_keeps_its_subtype(fake, tmp_path):
    fake.respond("claude", result("error_max_turns", result=None), code=1)
    got = RealWorld(tmp_path).run_session(tmp_path, sessions.implement(101))
    assert (got.subtype, got.ok, got.reason) == (
        "error_max_turns",
        False,
        "session_error",
    )
    assert (got.cost_usd, got.turns) == (1.25, 7)
    [call] = fake.calls("claude")
    assert call["argv"][:2] == ["-p", "/implement #101"]
    assert "--json-schema" not in call["argv"]


def test_unreadable_output_is_a_session_error(fake, tmp_path):
    fake.respond("claude", "Not logged in\n", code=1)
    got = RealWorld(tmp_path).run_session(tmp_path, sessions.implement(101))
    assert not got.ok and got.reason == "session_error"


def test_a_session_past_its_timeout_is_stopped_as_timeout(fake, tmp_path):
    fake.sleep("claude", 30)
    session = sessions.Session(
        "implement", "/implement #1", (), (), 1, 1.0, timeout_seconds=0.5
    )
    got = RealWorld(tmp_path).run_session(tmp_path, session)
    assert (got.subtype, got.reason) == ("timeout", "timeout")


def test_permission_denials_come_back_for_the_probe(fake, tmp_path):
    denial = {"tool_name": "Bash", "tool_input": {"command": "echo loop-deny-probe"}}
    fake.respond("claude", result(permission_denials=[denial]))
    got = RealWorld(tmp_path).run_session(tmp_path, sessions.probe())
    assert sessions.deny_won(got)


@pytest.mark.parametrize(
    ("check", "commands"),
    [
        ("tests", [["pytest", "-q"]]),
        ("ruff", [["ruff", "check"], ["ruff", "format", "--check"]]),
        ("ty", [["ty", "check"]]),
        ("frozen", [["pytest", "-q", "tests/frozen"]]),
    ],
)
def test_each_check_runs_its_tools_in_the_worktree(fake, tmp_path, check, commands):
    log = tmp_path / "check.log"
    assert RealWorld(tmp_path).run_check(tmp_path, check, log)
    sync, *runs = fake.calls("uv")
    assert sync["argv"][:2] == ["sync", "--frozen"]
    assert [c["argv"] for c in runs] == [
        ["run", "--frozen", "--project", str(tmp_path), *c] for c in commands
    ]
    assert {c["cwd"] for c in runs} == {str(tmp_path.resolve())}


def test_a_check_fails_at_the_first_failing_command_and_logs_it(fake, tmp_path):
    fake.respond("uv", "boom\n", code=1)  # the environment sync fails first
    assert not RealWorld(tmp_path).run_check(tmp_path, "ruff", tmp_path / "c.log")
    assert len(fake.calls("uv")) == 1
    assert "boom" in (tmp_path / "c.log").read_text()


def test_read_issue_returns_the_issue_or_none(fake, tmp_path):
    issue = {"number": 7, "url": "u", "title": "Iteration 1: x", "body": "b"}
    fake.respond("gh", json.dumps(issue))
    assert RealWorld(tmp_path).read_issue(7) == Issue(7, "u", "Iteration 1: x", "b")
    [call] = fake.calls("gh")
    assert call["argv"] == ["issue", "view", "7", "--json", "number,url,title,body"]
    fake.respond("gh", "", code=1)
    assert RealWorld(tmp_path).read_issue(8) is None


def test_close_issue_labels_then_closes_with_the_comment(fake, tmp_path):
    RealWorld(tmp_path).close_issue(7, "verdict", "loop-iteration")
    label, edit, close = (c["argv"] for c in fake.calls("gh"))
    assert label[:3] == ["label", "create", "loop-iteration"] and "--force" in label
    assert edit == ["issue", "edit", "7", "--add-label", "loop-iteration"]
    assert close == ["issue", "close", "7", "--comment", "verdict"]


def test_open_draft_pr_opens_a_draft_to_main_with_the_report_as_body(fake, tmp_path):
    fake.respond("gh", "https://github.com/o/r/pull/9\n")
    body = tmp_path / "report.md"
    url = RealWorld(tmp_path).open_draft_pr("loop/x", "Loop run x", body)
    assert url == "https://github.com/o/r/pull/9"
    [call] = fake.calls("gh")
    assert call["argv"] == [
        *("pr", "create", "--draft", "--base", "main", "--head", "loop/x"),
        *("--title", "Loop run x", "--body-file", str(body)),
    ]
    assert call["cwd"] == str(tmp_path.resolve())


def test_find_pr_gives_any_pr_from_the_branch_or_none(fake, tmp_path):
    fake.respond("gh", json.dumps([{"url": "https://github.com/o/r/pull/9"}]))
    assert RealWorld(tmp_path).find_pr("loop/x") == "https://github.com/o/r/pull/9"
    [call] = fake.calls("gh")
    assert call["argv"][:2] == ["pr", "list"]
    assert values(call["argv"], "--head") == ["loop/x"]
    assert values(call["argv"], "--state") == ["all"]
    fake.respond("gh", "[]")
    assert RealWorld(tmp_path).find_pr("loop/x") is None


def test_open_issues_lists_our_open_issues_with_the_prefix_filed_since(fake, tmp_path):
    def issue(number, title, created="2026-12-04T16:00:00Z"):
        return {"number": number, "url": f"u{number}", "title": title, "body": "b"} | {
            "createdAt": created
        }

    found = [
        issue(9, "Iteration 2: widen"),
        issue(8, "Fix Iteration 2: no"),
        issue(7, "Iteration 21: deepen"),
        issue(6, "Iteration 2: an older run's", created="2026-12-04T14:59:59Z"),
    ]
    fake.respond("gh", json.dumps(found))
    since = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
    issues = RealWorld(tmp_path).open_issues("Iteration 2:", since)
    assert issues == [Issue(9, "u9", "Iteration 2: widen", "b")]
    [call] = fake.calls("gh")
    assert call["argv"][:4] == ["issue", "list", "--state", "open"]
    assert values(call["argv"], "--author") == ["@me"]
    assert values(call["argv"], "--json") == ["number,url,title,body,createdAt"]
    assert values(call["argv"], "--search") == ['"Iteration 2:" in:title']


def test_scoring_runs_train_then_evaluate_with_the_seed_and_out(fake, tmp_path):
    out = tmp_path / "iter-001" / "seed-43"
    assert RealWorld(tmp_path).score_seed(tmp_path / "wt", 43, out)
    _, train, evaluate = (c["argv"] for c in fake.calls("uv"))
    flags = ["--seed", "43", "--out", str(out)]
    assert train[-6:] == ["shadow-trader", "train", *flags]
    assert evaluate[-6:] == ["shadow-trader", "evaluate", *flags]


def test_scoring_still_running_at_the_deadline_is_stopped_and_fails(fake, tmp_path):
    fake.sleep("uv", 30)
    deadline = datetime.now(UTC) + timedelta(seconds=0.5)
    started = time.monotonic()
    out = tmp_path / "seed-42"
    assert not RealWorld(tmp_path).score_seed(tmp_path, 42, out, deadline)
    assert time.monotonic() - started < 10
