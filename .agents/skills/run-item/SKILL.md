---
name: run-item
description: Use to take ONE plan item (e.g. M3 B2, X1) from spec to PR in this repo. Runs every phase of the AGENTS.md workflow in order — spec (Opus), build (Sonnet subagents), verify, review, commit, PR — calls the required skill for each phase, and cannot skip a phase: .agents/hooks/item_gate.py checks each one with code before the next may start. Use whenever the user says "run item", "build <item>", "next item", or starts work on a milestone item.
---

# Run one item, every phase, no skipping

`GATE` below means `python3 .agents/hooks/item_gate.py`. The gate is code: it checks files, git state and a log of which skills and agents were really called (written by a PostToolUse hook). Saying a phase is done does not make it done; only `GATE check` passing does.

## Rules

- Phases run in this order: **spec → build → verify → review → commit → pr**. Never start one before `GATE begin <item> <phase>` prints `OK`.
- Each phase **must call its skills with the Skill tool** (and its agents with the Agent tool). Reading a skill file is not calling it; the gate only counts real calls made after the phase began.
- If `GATE begin` or `GATE check` fails, fix exactly what it lists. Never edit `.claude/state/` (a Bash guard blocks it), never fake a call, never weaken the gate. A PR that changes code, specs or reviews without a tracked item is blocked. If a requirement truly does not apply, stop and ask the user.
- Never add a `Gate-skip:` line to a commit message. It is the user's escape hatch from the commit gate.
- The user's Communication SOP still governs chat: short status per phase, one decision per message.
- Model split: Opus (this session) writes the spec and judges; code is written only by Sonnet subagents.

## 0. Start

1. Read the item in `docs/superpowers/plans/milestones.md` and every **Affects:** line in `docs/data-audit.md` that names it.
2. Create the item's branch from up-to-date `main` (one item, one branch).
3. `GATE start <item>` (item id like `m3-b2`).

From here the item's six phases show on the Kanvas board of the main checkout, each with its skills, agents and output. Code updates them (`.agents/hooks/item_board.py`): `begin` and `check` move a card, each Skill or Agent call adds a note. Never update these cards yourself, and never wait for the board: it cannot change a gate result. Codex and OpenCode have no Skill/Agent hook, so there only the phases move. Once the spec check passes, code adds one Build card per `Task N` heading of the spec, listing its steps; each card finishes when all its boxes are ticked.

## 1. Spec (Opus)

`GATE begin <item> spec`, then call, in this order:
1. **Skill `pstack:architect`**: shape the files, types and signatures.
2. **Skill `pstack:principle-sequence-verifiable-units`**: order the build steps so each one can be checked on its own.
3. **Skill `writing-specs`**: write the page `docs/product-specs/<item>.html` and the design `docs/design-docs/<item>.md` (old items: `docs/superpowers/specs/<item>.md`); the design has ordered `- [ ]` steps (unticked), the tests to write first (names and behaviours, no code), and the command that proves each acceptance criterion.
4. **Skill `ml-science-discipline`**: check the leakage and split rules against the spec.
5. **Skill `ml-decision-review`**: review the spec. Fix what it finds.

`GATE check <item> spec` must pass. Commit the spec alone: until `GATE begin <item> build` prints `OK`, the commit gate denies any `git commit` that carries `scripts/`, `src/hotel_router/` or `tests/`. Show the user the page and wait for them to type `approved` (or `approve <item>`). Where the agent runs the repo's prompt hook (Claude Code, Codex), the hook records it and the guard refuses any call you make. Where there is no prompt hook (OpenCode and others), run `GATE approve <item>` once, in the same turn as the user's message, and only when that message is exactly an approval: never on your own, on a subagent's word or on a "yes" to something else. In those tools nothing blocks the command: the rule holds only because you follow it. Then set the item's row in `docs/product-specs/index.md` and `docs/design-docs/index.md` to `approved`, and to `verified` when the verify phase passes.

Then run `python3 .agents/hooks/item_board.py <item>`. If it prints `Turn on YOLO on <ID>`, pass that on with the summary: one click there approves the six cards and the task cards. Go on to the build without waiting for it; the board catches up at the next gate command or skill call.

## 2. Build (Sonnet subagents)

`GATE begin <item> build`, then:
1. **Skill `subagent-driven-development`**: dispatch each spec step to a Sonnet subagent (`model: sonnet`) and review it before the next. Tick each spec step `- [x]` as soon as it is done: the ticks move the task cards.
2. **Skill `pstack:tdd`** (bug fix) or **`writing-tests-from-diff`** (feature): every behaviour change has a test seen failing first.
3. Ask the user before any long or heavy run (training, downloads). If the spec is unclear or wrong: stop, fix the spec, then continue.

`GATE check <item> build` must pass.

## 3. Verify

`GATE begin <item> verify`, then:
1. **Skill `verify-hotel-router`**: run the real pipeline steps the item changed through `capture.sh` and keep the evidence paths.
2. **Skill `pstack:principle-prove-it-works`** and, when the item changes `data/` or `results/`, **`validate-data`**: check the measured numbers against an independent reference.
3. **Skill `ml-decision-review`**: review the results.

`GATE check <item> verify` must pass. Show the user the measured numbers (not test counts).

## 4. Review

`GATE begin <item> review`, then follow AGENTS.md "Before opening a PR":
1. **Skill `ml-decision-review`**: self-review every ML decision and result.
2. **Agent `ml-judge`**, fresh context: diff, changed files, `docs/data-audit.md`, `docs/plan.md`, the spec; told to look for problems.
3. **Agent `code-reviewer`**: code review against the spec.
4. Write both reviews to `docs/reviews/<item>.md` with the verdicts and `Judge reviewed commit: <sha>`. Bring the user one finding per message; fix confirmed findings.

`GATE check <item> review` must pass.

## 5. Commit

`GATE begin <item> commit`, then commit the work on the item's branch and run `GATE record-gate <item>` (ruff + full pytest on HEAD). Any commit after that needs a new `record-gate`.

`GATE check <item> commit` must pass.

## 6. PR

`GATE begin <item> pr`, then:
1. **Skill `pstack:technical-writing`**: write the description with the layout below. This layout replaces the headings in `opening-a-pr`.
2. **Skill `pstack:unslop`**: tighten the description.
3. **Fixed rules (code), first:** save the description to a scratch `.txt` file and run `python3 .agents/skills/verify-hotel-router/scripts/check_description.py <file>`. It must exit 0: never count by hand, and never send a failing draft to the reader. Run it again after every change to the text.
4. **Fresh-reader check (AI):** give a new `code-reviewer` agent only the description text. It answers: why, what problem, what changed and what didn't and why, what proves it, what is not proven. It says "cannot tell" instead of guessing. Fix any wrong or "cannot tell" answer, then repeat steps 3 and 4.
5. Push and `gh pr create --draft`. `pr_gate.py` blocks it if any earlier phase is missing.
6. Once the checks finish, add the status line (`approval_card.py --pr <number>`, see `verify-hotel-router`). Refresh it, and any text it makes wrong, after every new commit. The status line counts toward the limit.

### PR description layout

| Heading | Holds | Word budget |
| --- | --- | --- |
| `## Why` | Why now, and the problem it solves | 50 |
| `## What changed` | What changed, and what did not change and why | 70 |
| `## Verification` with `### Evidence`, `### Acceptance`, `### Gate` | Proof from `verify-hotel-router`, acceptance rows, gate results | 140 |
| `## Not proven and risk` | Review findings (what was fixed, what is accepted and why), limits and risks that could change the approval | 40 |

**Limit: under 40 lines with text and at most 550 words, tables included.** The budgets are a guide; the total is the limit. Never lose context to fit:

- The description makes sense without opening any link or comment. Links and comments only add detail (logs, extra examples).
- Write for a reader who knows nothing about the project: `## Why` says what the system does and what a "right" answer is, and gives the goal. Say whether this PR meets it. Explain each other model (baseline, LLM) and each control in a few words.
- The main result, what was left unchanged and why, and every limit that could change the approval stay in the description.
- If it does not fit, stop and tell the user. The user chooses: split the PR, or approve an exception for this PR.

`check_description.py` checks the limit, the headings and that `### Evidence` holds no test results. `pr_gate.py` runs it when Claude Code runs `gh pr create` or sets a body with `gh pr edit`: pass `--body-file`, and run that command on its own, with no `$(...)` or backticks. It does not see `gh api`, gh aliases, scripts or other wrappers that call gh, or edits made on GitHub: it catches mistakes, not deliberate evasion. It does not check that the numbers or the status line are right. The "Generated with Claude Code" line is not counted.

A length exception is the user's call: ask first. Then add a line `Length-exception: <reason>` to the body; the gate asks the user to allow it. It waives the length limit only. Never add that line without their yes.

`GATE check <item> pr` must pass. Stop here: merging is the user's call. After the merge, run `syncing-docs`.

## End

Print `GATE status <item>` (all six phases `done`; it also brings the board up to date) and a short status: done (with proof), next, Later list.
