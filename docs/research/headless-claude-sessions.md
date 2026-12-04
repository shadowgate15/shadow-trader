# Running Claude Code sessions headlessly from a script

Research for issue #240 (map #239, "Evaluate-change loop for a Profitable and Safe Agent"). Question: how should a Python (uv, 3.13) script in this repo drive two short, unattended Claude Code sessions per loop iteration? The first is *diagnose & propose*, which files an `Iteration N: <change>` issue. The second is *implement*, which runs the user's `implement` skill on that issue on a loop branch. The two candidates are the headless CLI (`claude -p`) and the Claude Agent SDK for Python.

Sources: Anthropic's Claude Code docs at code.claude.com (fetched 2026-12-04, partly through Context7 `/websites/code_claude` and `/websites/code_claude_en_agent-sdk`). Local checks were made against Claude Code **2.1.332** (`claude --version`, `claude --help`, and two short `claude -p` runs on `haiku`). Anything not confirmed by a doc or a local run is marked **Assumption**.

## Answer in brief

- **They are the same engine.** The docs call `claude -p` "using the Agent SDK via the CLI". The Python SDK "runs the Claude Code binary", which it bundles. Every option the loop needs exists in both under matching names: turns, budget, model, permissions, cwd, setting sources and structured output. The result payload has the same fields in both.
- **Skills and CLAUDE.md load by default in both.** `--bare` turns them off in the CLI, and `setting_sources=[]` turns them off in the SDK. A prompt of `/implement <issue>` dispatches the skill in both, even though it has `disable-model-invocation: true`. That flag only stops *Claude* from invoking the skill on its own.
- **Unattended permissions:** `-p` and SDK runs with no mode set start in Manual mode, which denies anything that needs approval. For this loop, use `dontAsk` plus an explicit allow list and a deny list, and add `--permission-prompts none`. Do not use `bypassPermissions` on this machine. The docs limit it to isolated containers and VMs.
- **Success and output:** the CLI exits 0 or non-zero, and `--output-format json` returns `subtype`, `is_error`, `num_turns`, `total_cost_usd`, `session_id`, `permission_denials`, plus `structured_output` when `--json-schema` is given. Both were verified locally. The SDK yields a `ResultMessage` with the same fields, and a single-shot `query()` *raises* after an error result.
- **Limits:** `--max-turns` / `max_turns` and `--max-budget-usd` / `max_budget_usd` exist, and both default to no limit. The budget is a client-side estimate that can overshoot. There is no wall-clock limit, so the script must enforce its own timeout.
- **Branch:** neither tool selects a git branch. The script should `git worktree add <path> <loop-branch>` and run the session with that directory as its working directory. `--worktree` is the wrong tool here: it always makes a new `worktree-<name>` branch.
- **Model:** pin a full model ID (for example `claude-opus-5-5`) with `--model` / `model=`, because aliases "update over time".
- **Recommendation: headless CLI (`claude -p`) called with `subprocess` from the Python script** (reasons in §8).

## 1. Starting a session that runs a skill; do skills and CLAUDE.md load?

### What loads by default

- **CLI:** "Without [`--bare`], `claude -p` discovers and loads them as an interactive session would, including anything configured in the working directory or `~/.claude`". Here "them" means hooks, skills, custom commands, subagents, MCP servers, auto memory and CLAUDE.md. `--bare` skips all of these. It also "never reads OAuth credentials", so it needs `ANTHROPIC_API_KEY`. The docs say `--bare` "will become the default for `-p` in a future release". ([headless](https://code.claude.com/docs/en/headless#start-faster-with-bare-mode))
  - **Consequence:** do **not** pass `--bare`. Pass `--setting-sources user,project` explicitly instead, so the run stays correct if the default changes. **Assumption:** an explicit `--setting-sources` still loads skills and CLAUDE.md once `--bare` becomes the default. The docs do not say how the two interact.
- **SDK:** "When you omit `settingSources`, `query()` reads the same filesystem settings as the Claude Code CLI: user, project, and local settings, CLAUDE.md files, and `.claude/` skills, agents, and commands." `"user"` loads `~/.claude/CLAUDE.md`, `~/.claude/rules/*.md` and `~/.claude/skills/`. `"project"` loads `<cwd>/CLAUDE.md` (and the CLAUDE.md files of parent directories), and also `.claude/skills` from `<cwd>` up to the repository root. ([claude-code-features](https://code.claude.com/docs/en/agent-sdk/claude-code-features))
- Some inputs are read **regardless of setting sources**: auto memory, `~/.claude.json`, and **claude.ai MCP connectors** (these load "when the session authenticates with your claude.ai login"). To keep connectors out, pass `--strict-mcp-config` / `strict_mcp_config=True`. (same page)
- The `implement` skill lives at `~/.claude/skills/implement/SKILL.md`, a personal skill. It loads under the `user` source whatever the working directory is. ([skills](https://code.claude.com/docs/en/skills), "Where skills load from")

### Dispatching `/implement`

- **CLI:** "User-invoked skills and custom commands work. Include `/skill-name` in the prompt string and Claude Code expands it before running." ([headless](https://code.claude.com/docs/en/headless#create-a-commit), note on command support in `-p`)
- **SDK:** "Send a command by including it in your prompt string … Sending `/<name>` runs a user-invocable skill even when your `skills` list omits it." The `system/init` message lists dispatchable commands in `slash_commands`, so the script can check that `implement` is there before going on. ([agent-sdk/skills](https://code.claude.com/docs/en/agent-sdk/skills#dispatch-commands-by-name))
- **`disable-model-invocation: true`:** "Claude can't invoke the skill on its own", but in the invocation table "You can invoke: Yes". The skill's description is left out of context and the full skill loads when it is invoked. ([skills](https://code.claude.com/docs/en/skills)) The skills page does not mention `-p` or the SDK specifically for this flag. It is a **reasonable inference, not a quoted guarantee**, that a prompt-string dispatch counts as user invocation in both. Smoke-test it once (§9).
- **Arguments:** "Through the Agent SDK or `claude -p`, Claude Code loads only the first skill, with the rest of the line as its arguments." So the prompt `/implement #251` passes `#251` as the arguments. `implement`'s SKILL.md has no `$ARGUMENTS` placeholder. **Assumption:** Claude Code still shows the trailing text to Claude, as it does interactively. The smoke test should confirm that Claude states the issue title, as the skill asks.
- **Implications of the skill's text for an unattended run:**
  - "If the reference is ambiguous, ask." With no human present, `AskUserQuestion` is denied (it is in "Actions no mode auto-approves"). `--permission-prompts none` removes it altogether. Always pass an exact `#N` reference.
  - It calls the Skill tool for `tdd` and `code-review`. Both skills are model-invocable, so `Skill` must be allowed. `code-review` "runs both reviews in parallel sub-agents", so `Agent` must be allowed too.
  - "Commit your work to the current branch." That is why the session must start inside the loop branch's worktree (§5).
- **Diagnose session:** this is a plain prompt, not a skill. Give it the issue's required shape, and use `--json-schema` so it returns the issue number (§3).

## 2. Permissions for unattended runs

### Default and modes

- "In Claude Code v2.1.302 or later, `claude -p` and Agent SDK runs with no permission mode set start in Manual mode … Calls needing approval are denied unless you approve them with an allow rule, hook, `canUseTool` callback, or `--permission-prompt-tool`." ([permission-modes](https://code.claude.com/docs/en/permission-modes))
- The modes are `default`/`manual`, `acceptEdits`, `plan`, `auto`, `dontAsk` and `bypassPermissions`. The CLI flag is `--permission-mode`. In the Python SDK, `PermissionMode = Literal["default", "acceptEdits", "plan", "dontAsk", "bypassPermissions", "auto"]`. ([cli-reference](https://code.claude.com/docs/en/cli-reference), [agent-sdk/python](https://code.claude.com/docs/en/agent-sdk/python))
  - **`dontAsk`:** "Never prompts. Tools pre-approved by permission rules run, and so do calls that need no approval in `default` mode, such as file reads inside your working directories. Every call that would otherwise prompt is denied". The docs list it as best for "Headless agents with nobody to approve calls" and "Locked-down CI and scripts". ([agent-loop](https://code.claude.com/docs/en/agent-sdk/agent-loop#permission-mode))
  - **`acceptEdits`:** auto-approves file edits and `mkdir`/`touch`/`mv`/`cp` inside the working directories. Other shell commands still need an allow rule.
  - **`auto`:** "a classifier review[s] most actions instead of you". It needs a supported model, for example Opus 4.6 or later or Sonnet 4.6 or later on the Anthropic API.
  - **`bypassPermissions`:** "Only use this mode in isolated environments like containers, VMs, or dev containers without internet access … offers no protection against prompt injection". It is refused as root.
- **`--allowedTools` does not restrict.** It "auto-approves listed tools … Tools not listed are still available". To remove tools, use `--disallowedTools` / `disallowed_tools`, which "blocks listed tools, regardless of other settings", or `--tools` to restrict the built-in set. Rules use permission-rule syntax, for example `Bash(git commit *)`. "The space before `*` is important". ([headless](https://code.claude.com/docs/en/headless#create-a-commit), [agent-loop](https://code.claude.com/docs/en/agent-sdk/agent-loop#tool-permissions))
- **`--permission-prompts none`** (v2.1.259+): anything that would prompt is denied, Claude "is told that nobody can approve the request and not to retry it", and `AskUserQuestion` is removed. Denials show up in the result's `permission_denials`. In the SDK, TypeScript has `permissionPrompts: 'none'`. The Python reference lists no field for it, so **assumption:** pass it through `extra_args={"permission-prompts": "none"}`. `extra_args` is documented as "Additional CLI arguments to pass directly to the CLI". ([headless](https://code.claude.com/docs/en/headless#turn-off-permission-prompts-in-unattended-runs))
- Some actions are never auto-approved in any mode: explicit ask rules, `AskUserQuestion`, and recognised critical-path `rm`/`rmdir`. ([permission-modes](https://code.claude.com/docs/en/permission-modes))
- **Hazard:** "Without `--bare`, a `-p` session runs the hooks in a project's `.claude/settings.json` and connects the servers in its `.mcp.json` … A `-p` session shows no workspace trust dialog". This repo is the user's own, so this is acceptable. It does mean a change committed by an earlier iteration could add a hook that later sessions run. ([headless](https://code.claude.com/docs/en/headless#start-faster-with-bare-mode))

### What is safe to grant (proposal, not from docs)

Use `dontAsk` with explicit lists, so that anything unlisted is denied rather than left to a classifier:

| | Diagnose & propose | Implement |
| - | - | - |
| Allow | `Read`, `Glob`, `Grep`, `Bash(uv run python *)` (probes), `Bash(gh issue create *)`, `Bash(gh issue view *)`, `Bash(git log *)`, `Bash(git diff *)` | `Read`, `Edit`, `Write`, `Glob`, `Grep`, `Skill`, `Agent`, `Bash(uv run *)`, `Bash(uv sync *)`, `Bash(git add *)`, `Bash(git commit *)`, `Bash(git status *)`, `Bash(git diff *)`, `Bash(git log *)`, `Bash(gh issue view *)` |
| Deny | `Edit`, `Write`, `Bash(git commit *)`, `Bash(git push *)`, `Bash(uv run train *)` (full training), `WebFetch`, `WebSearch` | `Bash(git push *)`, `Bash(git checkout *)`, `Bash(git switch *)`, `Bash(git reset *)`, `Bash(git rebase *)`, `Bash(gh issue close *)`, `Bash(gh pr *)`, `Bash(uv run train *)`, `Bash(uv add *)`, `WebFetch`, `WebSearch` |

- The deny list matches the map: the script, not Claude, trains, scores, closes issues and decides keep or revert. `Bash(uv run *)` with `Bash(uv run train *)` denied lets `implement` run `pytest`, `ruff` and `ty` but not training. **Assumption:** a deny rule beats a broader allow rule. The docs say disallowed tools block "regardless of other settings", but this exact pattern-against-pattern case was not tested.
- Check the actual entry-point names (`train`, `evaluate`) in `pyproject.toml` when writing the Spec.
- The diagnose session's "about 10 CPU-minutes" for probes cannot be enforced through permissions. **Assumption:** it can be enforced with `BASH_DEFAULT_TIMEOUT_MS` (documented as the Bash tool's default timeout; [headless](https://code.claude.com/docs/en/headless#give-a-long-subagent-command-more-time)) together with the overall wall-clock timeout in §4.

## 3. Detecting success and getting structured output

### CLI

- "Claude Code exits with code 0 on success and a non-zero code when the run fails … When a failure happens inside the run, such as missing authentication, Claude Code prints the failure as the result on stdout." SIGTERM gives exit code 143 and leaves the turn unfinished. Send SIGINT first to end the turn cleanly. ([headless](https://code.claude.com/docs/en/headless))
- `--output-format json` prints one JSON object. **Verified locally** (2.1.332). A normal run exits 0 with `type: "result"`, `subtype: "success"`, `is_error: false`, `num_turns`, `result` (the final text), `session_id`, `total_cost_usd`, `usage`, `modelUsage`, `permission_denials`, `terminal_reason: "completed"` and `stop_reason`. A run that hit `--max-turns 1` **exited 1** with `subtype: "error_max_turns"`, `is_error: true`, `terminal_reason: "max_turns"`, `errors: ["Reached maximum number of turns (1)"]` and `result: null`. Cost was still reported.
- `--json-schema '<schema>'` with `--output-format json` puts schema-conforming output in `structured_output`. "If a run ends without valid structured output … the response has no `structured_output` field. Before your script uses `structured_output`, check that the field is present." ([headless](https://code.claude.com/docs/en/headless#get-structured-output)) For diagnose, a schema like `{"issue_number": int, "title": str}` lets the script pick up the handoff without parsing text.
- `stream-json` (with `--verbose`) gives line-by-line events, including `system/init` (model, tools, `skills`, `slash_commands`, `mcp_servers`) and `permission_denied`. It is useful for a per-session transcript log. The final `result` line has the same shape.

### SDK

- `query()` yields `SystemMessage` (`init`), `AssistantMessage`, `UserMessage` and finally `ResultMessage`. The `ResultMessage` fields are `subtype`, one of `"success"`, `"error_during_execution"`, `"error_max_turns"`, `"error_max_budget_usd"` and `"error_max_structured_output_retries"`. The other fields are `is_error`, `num_turns`, `session_id`, `stop_reason`, `total_cost_usd`, `usage`, `result`, `structured_output`, `model_usage`, `permission_denials`, `errors` and `terminal_reason`. ([agent-sdk/python](https://code.claude.com/docs/en/agent-sdk/python#resultmessage))
- "A single-shot `query()` call yields the final result message, then raises an error … The underlying Claude Code process also exits with a nonzero code." After a crash the result is `error_during_execution`, with cost fields that may be zeroed. Structured output uses the `output_format` option. ([agent-loop](https://code.claude.com/docs/en/agent-sdk/agent-loop#handle-the-result))

### In both

`subtype == "success"` means only that the *loop* ended normally. It does not mean the work is good. The map already makes the script check the outcome itself:

- after diagnose: the issue exists (`gh issue view N`);
- after implement: a new commit exists on the loop branch, the working tree is clean, and tests, ruff, ty and `train` pass.

Check `stop_reason == "refusal"` and a non-empty `permission_denials` too, and log both.

## 4. Limits on turns, cost and tokens

| Limit | CLI | SDK (Python) | Default | Notes |
| - | - | - | - | - |
| Turns | `--max-turns N` (print mode only; hidden from `--help` in 2.1.332 but documented and verified) | `max_turns` | none | One turn is one model call plus its tool calls. The final text-only reply counts as a turn. Hitting the limit gives `error_max_turns` and no `result`. |
| Spend (USD) | `--max-budget-usd X` (print mode only) | `max_budget_usd` | none | A client-side estimate. Checked after each response, so it "can pass the cap by up to the cost of that one response, plus anything that subagents still running … spend". Subagent spend counts. Gives `error_max_budget_usd`. |
| Reasoning depth | `--effort low…max` | `effort` | resolved by Claude Code | Indirectly lowers tokens per turn. |
| Tokens | none found | none found (an SDK `task_budget` option exists; its semantics were not checked) | — | Read `usage` / `modelUsage` afterwards. |
| Wall clock | none | none | — | The script must enforce it: `subprocess.run(timeout=…)`, or SIGINT then kill. The SDK equivalent is `asyncio.wait_for` plus `interrupt()`. |

Sources: [cli-reference](https://code.claude.com/docs/en/cli-reference), [agent-loop § Turns and budget / Budget headroom](https://code.claude.com/docs/en/agent-sdk/agent-loop#turns-and-budget).

- **Background work:** a `-p` run waits for background work, such as background subagents and commands, for up to 10 minutes idle by default (`CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`). Also: "When a subagent's long command moves to the background at its timeout, a `claude -p` run can exit with code 0 before the command finishes". Raise `BASH_DEFAULT_TIMEOUT_MS` above the test suite's run time. ([headless § Background tasks at exit](https://code.claude.com/docs/en/headless#background-tasks-at-exit))
- **Assumption:** with a subscription (claude.ai) login, `total_cost_usd` is still an API-price estimate, not a bill. So `--max-budget-usd` works as a usage cap even though no money is charged per call. The docs call the figures "client-side estimates" without saying how they relate to subscriptions.
- This settles the map's open point, "a cost/token budget per Claude session": cap each session by turns, budget and wall clock. Treat any non-`success` subtype or a timeout as "the session produced nothing", which rejects the iteration.

## 5. Working directory, worktree and branch

- **CLI:** the session works in the process's working directory (`subprocess.run(..., cwd=worktree)`). `--add-dir` grants extra directories.
- **SDK:** the `cwd` option. "The `cwd` option determines where the SDK looks for project-level inputs." ([claude-code-features](https://code.claude.com/docs/en/agent-sdk/claude-code-features))
- **`--worktree` / `-w` does not fit.** It creates `<repo>/.claude/worktrees/<name>` "on a new branch named `worktree-<name>`", branching from the default branch (or `HEAD` with `worktree.baseRef: "head"`). "You can't set `worktree.baseRef` to a branch name. To start a worktree from a specific existing branch, create it with git directly." Also, "Non-interactive runs with `-p` have no exit prompt, so Claude doesn't clean up their worktrees". ([worktrees](https://code.claude.com/docs/en/worktrees))
- **Recommended approach:** the script owns git.
  1. Once per loop: `git worktree add ../shadow-trader-loop <loop-branch>` (documented under "Manage worktrees manually"), then `uv sync` there, because "a worktree is a fresh checkout".
  2. Run each session with `cwd` set to that path.
  3. To revert, the script resets the branch itself (`git reset --hard <incumbent>` in the worktree).
  4. Deny `git checkout`/`switch`/`reset` to Claude (§2), so the session cannot leave the branch.
- Project skills, CLAUDE.md and `.claude/settings.json` are read from the worktree's checkout. A worktree with no `.claude/skills` of its own reads the main checkout's project skills. That does not matter here, because `implement` is a personal skill.
- The main checkout and the worktree share `.git`. "Yes, and don't ask again" approvals are saved to the main checkout's `.claude/settings.local.json`, but that cannot happen in a `dontAsk` run.

## 6. Pinning the model

- **CLI:** `--model <alias|full name>`, which overrides the `model` setting and `ANTHROPIC_MODEL`. **SDK:** `model=`. ([cli-reference](https://code.claude.com/docs/en/cli-reference))
- "Aliases point to the recommended version for your provider and update over time … To pin to a specific version, use the full model name, for example `claude-opus-5-5`, or set the corresponding environment variable like `ANTHROPIC_DEFAULT_OPUS_MODEL`." ([model-config](https://code.claude.com/docs/en/model-config))
- **Pin it.** The loop compares iterations against each other, so the agent doing the changing should not silently change model halfway through a run. Make the pinned ID a configurable default and write the `modelUsage` keys into each ledger record.
- **Subagents** (`code-review`'s reviewers) inherit the session's model unless a subagent definition sets one. `CLAUDE_CODE_SUBAGENT_MODEL` can also set it. (same page)
- Do not pass `--fallback-model`, which lists models to fall back to "when the primary model is overloaded or not available". It would undo the pin. Let an overloaded run fail and count as a rejected session instead.
- Consider pinning `--effort` too, for the same reason.

## 7. Authentication (not asked, but it decides the choice)

- **CLI:** without `--bare`, `claude -p` uses the existing Claude Code login. Verified locally: the run succeeded with no `ANTHROPIC_API_KEY`, and the result carried a `credential_expires_at` field.
- **SDK:** the quickstart says to set `ANTHROPIC_API_KEY` (or Bedrock, Vertex or Foundry credentials). Both the overview and the quickstart say: "Unless previously approved, Anthropic does not allow third party developers to offer claude.ai login or rate limits for their products, including agents built on the Claude Agent SDK. Use the API key authentication methods described in this document instead." ([agent-sdk/overview](https://code.claude.com/docs/en/agent-sdk/overview), [quickstart](https://code.claude.com/docs/en/agent-sdk/quickstart))
  - **Assumption:** the bundled binary would probably pick up the same local login, and a personal script is not a third-party product. But the SDK docs only document API-key authentication, while the CLI docs plainly cover running `-p` on the user's own login.

## 8. Comparison and recommendation

| Concern | `claude -p` via `subprocess` | Agent SDK (`claude-agent-sdk`) |
| - | - | - |
| Engine and options | Same loop and the same flags | Same loop. Options map one-to-one (`max_turns`, `max_budget_usd`, `model`, `cwd`, `permission_mode`, `allowed_tools`, `disallowed_tools`, `setting_sources`, `output_format`) |
| Skill dispatch | `/implement #N` as the prompt (documented) | `/implement #N` as the prompt (documented) |
| Result | One JSON object on stdout plus the exit code. Verified locally. | Typed `ResultMessage`. `query()` raises on an error result. |
| Unattended denial | `--permission-prompts none` | TS: `permissionPrompts`. Python: only through `extra_args` (assumption). |
| Extra control | `--settings` JSON for hooks and rules | In-process `can_use_tool` callback and Python hook callbacks |
| Dependencies | The installed `claude` (already present). The script stays synchronous. | `uv add claude-agent-sdk`, which bundles a binary. The script needs asyncio. |
| Auth | Existing login (documented, verified) | Docs prescribe an API key |
| Timeouts | `subprocess.run(timeout=…)` | `asyncio.wait_for` plus `interrupt()` |

**Recommendation: use the headless CLI.** The script calls `claude -p` through `subprocess.run` with:

- `--output-format json`, plus `--json-schema` for diagnose;
- `--model <pinned full ID>` and `--effort <level>`;
- `--max-turns`, `--max-budget-usd`, and a `subprocess` timeout;
- `--permission-mode dontAsk`, `--permission-prompts none`, and per-session `--allowedTools` / `--disallowedTools`;
- `--setting-sources user,project` and `--strict-mcp-config`;
- `cwd` set to the loop branch's worktree.

The prompts are a diagnose prompt and `/implement #N`.

Why not the SDK: it adds nothing this loop needs.

- The sessions run fire-and-forget. Permission decisions are static lists, and the script judges the outcome itself, so in-process callbacks and typed message streams would go unused.
- It adds a dependency and asyncio to an otherwise synchronous script.
- Its documented authentication path is an API key, which the user's current setup does not use.

The same docs page covers both tools, so moving to the SDK later is a small change if per-call approval callbacks ever become necessary.

## 9. Open points to settle before or during the Spec

- **Smoke test (one cheap run):** in the loop worktree, run `claude -p "/implement #<a trivial test issue>" --output-format stream-json --verbose --max-turns 3 …` and check four things:
  1. `system/init.slash_commands` includes `implement`;
  2. the skill expands despite `disable-model-invocation`;
  3. the issue reference reaches Claude;
  4. `Skill`/`Agent` calls are not denied.
- Confirm that a narrow deny rule (`Bash(uv run train *)`) wins over a broad allow rule (`Bash(uv run *)`) in `dontAsk`.
- Choose the turn, budget and timeout defaults from one manual run of each session. Record `num_turns` and `total_cost_usd`, and add headroom.
