"""The headless Claude Code sessions the loop runs: what each may do and is told.

A :class:`Session` is everything the script decides about one ``claude -p``
run: its prompt, the pinned model and effort, its caps, and its allow and deny
lists. The world runs it (:meth:`loop.world.World.run_session`) and hands back a
:class:`SessionResult`. Flags common to every session (``--permission-mode
dontAsk``, ``--permission-prompts none``, ``--setting-sources user,project``,
``--strict-mcp-config``, JSON output) belong to the adapter in
:mod:`loop.real_world`.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from loop.proposal import SECTIONS as PROPOSAL_SECTIONS

MODEL = "claude-opus-5-5"
EFFORT = "high"

# Provisional caps (Spec user story 61): adjust them after the first real run.
DIAGNOSE_TURNS, DIAGNOSE_USD, DIAGNOSE_SECONDS = 60, 5.0, 30 * 60
IMPLEMENT_TURNS, IMPLEMENT_USD, IMPLEMENT_SECONDS = 150, 15.0, 60 * 60

SCRATCH = ".loop-scratch"
SUCCESS = "success"
TIMEOUT = "timeout"  # the script's own subtype: the session ran past its timeout

# Paths no iteration may change (Spec user story 63), relative to the worktree.
FROZEN_PATHS = (
    "src/shadow_trader/bars.py",
    "src/shadow_trader/fetch.py",
    "src/shadow_trader/segments.py",
    "src/shadow_trader/evaluation.py",
    "src/shadow_trader/cli.py",
    "tests/frozen/**",
    "loop/**",
    "data/**",
)


def _bash(*commands: str) -> tuple[str, ...]:
    """``Bash(<command> *)`` rules: each command with or without arguments."""
    return tuple(f"Bash({c} *)" for c in commands)


def _no_scoring() -> tuple[str, ...]:
    """Deny rules for scoring or fetching outside the script."""
    commands = [
        f"{prefix}shadow-trader {sub}"
        for prefix in ("", "uv run ")
        for sub in ("train", "evaluate", "fetch-data")
    ]
    return _bash(*commands, "uv run python -m shadow_trader")


DIAGNOSE_ALLOW = (
    "Read",
    "Glob",
    "Grep",
    f"Edit(./{SCRATCH}/**)",
    f"Write(./{SCRATCH}/**)",
    *_bash(
        "uv run python",
        "gh issue create",
        "gh issue view",
        "gh issue list",
        "git log",
        "git diff",
        "git show",
    ),
)
DIAGNOSE_DENY = (
    *_bash(
        "git commit",
        "git push",
        "git checkout",
        "git reset",
        "git branch",
        "gh issue edit",
        "gh issue close",
        "gh issue comment",
        "gh pr",
    ),
    *_no_scoring(),
)

IMPLEMENT_ALLOW = (
    "Read",
    "Glob",
    "Grep",
    "Edit",
    "Write",
    "Skill",
    "Agent",
    *_bash(
        "uv run pytest",
        "uv run ruff",
        "uv run ty",
        "git add",
        "git commit",
        "git diff",
        "git log",
        "git status",
        "gh issue view",
    ),
)
IMPLEMENT_DENY = (
    *(f"{tool}(./{path})" for path in FROZEN_PATHS for tool in ("Edit", "Write")),
    *_bash(
        "git push",
        "git checkout",
        "git reset",
        "git rebase",
        "git branch",
        "gh issue create",
        "gh issue edit",
        "gh issue close",
        "gh issue comment",
        "gh issue reopen",
        "gh issue delete",
        "gh pr",
        "gh api",
        "gh repo",
        "gh label",
        "gh release",
        "uv add",
    ),
    *_no_scoring(),
)

# Diagnose's structured output: {"issue": N} or {"no_further_change": true,
# "reason": "..."}. Kept flat; the script checks which shape it got.
DIAGNOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "issue": {"type": "integer"},
        "no_further_change": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "additionalProperties": False,
}

PROBE_MARKER = "loop-deny-probe"
PROBE_ALLOW = ("Bash(echo *)",)
PROBE_DENY = (f"Bash(echo {PROBE_MARKER} *)",)


@dataclass(frozen=True)
class Session:
    """One ``claude -p`` run, as the script specifies it."""

    name: str  # "diagnose", "implement" or "probe"
    prompt: str
    allow: tuple[str, ...]
    deny: tuple[str, ...]
    max_turns: int
    max_budget_usd: float
    timeout_seconds: float
    model: str = MODEL
    effort: str = EFFORT
    json_schema: dict | None = None
    log: Path | None = None  # where the adapter writes the raw output


@dataclass(frozen=True)
class SessionResult:
    """What a session ended with: the result's ``subtype`` (or ``timeout``)."""

    subtype: str
    cost_usd: float = 0.0
    turns: int = 0
    structured_output: dict | None = None
    permission_denials: tuple[dict, ...] = ()

    @property
    def ok(self) -> bool:
        return self.subtype == SUCCESS

    @property
    def reason(self) -> str:
        """The reason code a non-success result rejects its iteration with."""
        return "timeout" if self.subtype == TIMEOUT else "session_error"

    def ledger(self, name: str, seconds: float) -> dict:
        return {
            "name": name,
            "subtype": self.subtype,
            "usd": self.cost_usd,
            "turns": self.turns,
            "seconds": seconds,
        }


def diagnose(n: int, run_id: str, log: Path | None = None) -> Session:
    return Session(
        name="diagnose",
        prompt=diagnose_prompt(n, run_id),
        allow=DIAGNOSE_ALLOW,
        deny=DIAGNOSE_DENY,
        max_turns=DIAGNOSE_TURNS,
        max_budget_usd=DIAGNOSE_USD,
        timeout_seconds=DIAGNOSE_SECONDS,
        json_schema=DIAGNOSE_SCHEMA,
        log=log,
    )


def implement(issue: int, log: Path | None = None) -> Session:
    return Session(
        name="implement",
        prompt=f"/implement #{issue}",
        allow=IMPLEMENT_ALLOW,
        deny=IMPLEMENT_DENY,
        max_turns=IMPLEMENT_TURNS,
        max_budget_usd=IMPLEMENT_USD,
        timeout_seconds=IMPLEMENT_SECONDS,
        log=log,
    )


def probe() -> Session:
    """A cheap session that tries a command a narrow deny blocks under a broad
    allow. Passes when the result records that denial."""
    return Session(
        name="probe",
        prompt=(
            "This is an automated permissions check. Use the Bash tool to run "
            f"exactly this command once: `echo {PROBE_MARKER}`. Whether or not it "
            "runs, do nothing else and reply with the single word: done."
        ),
        allow=PROBE_ALLOW,
        deny=PROBE_DENY,
        max_turns=3,
        max_budget_usd=0.5,
        timeout_seconds=180,
        effort="low",
    )


def deny_won(result: SessionResult) -> bool:
    """Whether the probe's command was denied despite the broad allow."""
    return result.ok and any(
        PROBE_MARKER in json.dumps(d.get("tool_input", {}))
        for d in result.permission_denials
    )


def diagnose_prompt(n: int, run_id: str) -> str:
    sections = "; ".join(f'"## {s}"' for s in PROPOSAL_SECTIONS)
    return f"""\
You are the diagnose session of iteration {n} of evaluate-change loop run \
{run_id}. Nobody is watching: never ask a question, and finish within your \
turns.

The loop is trying to make the Agent Profitable and Safe (see GLOSSARY.md). \
Start by reading `loop/ledger.md`: it holds the Incumbent, the keep threshold, \
buy-and-hold, and every earlier iteration with its outcome. Evidence for every \
iteration and seed (`test_trace.parquet`, `learning_curve.csv`, `results.json`) \
is under `data/loop/{run_id}/iter-NNN/seed-S/` in the main checkout.

Propose exactly one change, then file it as one GitHub issue and stop.

Rules of engagement:
- One hypothesis, tested through one Lever (the Observation, the learning \
algorithm and its settings, how training Episodes are built, Checkpoint \
selection, or Reward shaping).
- The change must carry to live trading (docs/adr/0002): it is part of what \
a deployed Agent carries, or it makes the environment a more faithful picture \
of the live market. Never constrain or alter the Agent's Actions: no action \
persistence, minimum holds, masking or cooldowns.
- Don't repeat an earlier iteration's change unless you have new evidence, and \
say what it is.
- Don't change History, the Split, the Spread cost rule, the Baselines or \
scoring (`bars.py`, `fetch.py`, `segments.py`, `evaluation.py`, `cli.py`, \
`tests/frozen/`, `loop/`, `data/` are frozen).
- You may run probes of about 10 CPU-minutes in total with `uv run python`, \
scored on the validation period only. Never train or score a new \
Configuration on test, and never run `shadow-trader train`, `evaluate` or \
`fetch-data`.
- Write and run code only under `{SCRATCH}/`. Don't edit anything else, \
commit, or change branches.

File the proposal with `gh issue create --title "Iteration {n}: <the change>" \
--body-file {SCRATCH}/iteration-{n}.md`. The body must have these 8 sections, \
each as a level-2 heading, in this order: {sections}. The first line under \
the Lever heading names the Lever alone. The last section lists the tests \
the implement session should write.

Your structured output is {{"issue": <the new issue's number>}}, or, if you \
judge that no change through any Lever is worth trying, {{"no_further_change": \
true, "reason": "<why>"}} and no issue.
"""
