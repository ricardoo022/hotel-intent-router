# Stage 1: two documents per feature, and no code before Ricardo approves

> **For agentic workers:** built with `subagent-driven-development`, one task at a time. Opus writes this spec and judges; Sonnet subagents write all code and tests. Steps use `- [x]`.

**Goal:** every new item has a one-page visual for Ricardo and a detailed design for the agent, and the item gate refuses to start the build until Ricardo has approved that exact page.

**Architecture:** `item_gate.py` stays the one owner of item state. A new `prompt` subcommand runs on the `UserPromptSubmit` hook, recognises Ricardo's approval message and stores the page's sha256 in the item's state. The spec phase then compares that hash with the page on disk. Alternative rejected: a status line in the page or index as the approval. The agent writes those files, so it could approve itself.

**Tech Stack:** Python standard library, system python3 (3.9 syntax), pytest.

**Code or AI:** recognising the approval, comparing hashes, checking sections and PR sizes are code. Writing the page and the design, asking questions and choosing the split are AI: they are judgment.

## Global Constraints

- Hooks: stdlib only, no 3.10+ syntax. A broken `prompt` hook never blocks Ricardo's message: always exit 0.
- Nothing hotel-specific in the new templates or the new gate code, so they can be copied to another project.
- Edit only `.claude/`, then run `python3 .github/scripts/sync_agents.py`. Never edit `.agents/skills/` or `.codex/` by hand.
- Under 400 code lines per PR (lines added + deleted under `src/`, `scripts/`, `tests/`).

## Why and problem

`run-item` tells the agent to approve its own spec, and specs are long: the median of the 19 existing ones is about 2,100 words. Example: `m7-x1.md` has 1,943 words, so Ricardo sees a 5-line summary and meets the real decision at the PR.

## Not changing

- The 19 existing specs and items already started: they keep `docs/superpowers/specs/` and need no approval.
- The other five phases, the judge and `pr_gate.py`'s proof rules: later stages.
- `pr_size.py`: what counts towards 400 is an open Stage 2 decision.
- Branch protection: a GitHub setting, Ricardo's call.

## Proof

- **Before:** `begin <item> build` prints `OK` with no word from Ricardo.
- **After:** in a throwaway repo, the same command prints the missing approval; after the real hook receives `approve <item>` it prints `OK`; after one byte of the page changes it refuses again.
- **Did not work if:** any other message counts as approval, or, where the repo's hooks run (Claude Code, Codex), an agent's shell command can record one. Tools with no hooks rely on `run-item` (see Limits).

No control: no model or data claim.

## Files

- Modify `.agents/hooks/item_gate.py`: paths, page check, `prompt` subcommand, guard.
- Modify `.agents/hooks/item_board.py`: the spec card names the two new files.
- Modify `.agents/hooks/pr_gate.py`: `ITEM_PATHS` gains the two new folders.
- Modify `.claude/settings.json`: register `UserPromptSubmit`.
- Modify `.github/scripts/check_spec_plan.py`: also read `docs/design-docs/`.
- Create `docs/product-specs/index.md`, `docs/design-docs/index.md`.
- Create `.claude/skills/writing-specs/templates/page.html` and `design.md`.
- Modify `.claude/skills/writing-specs/SKILL.md`, `.claude/skills/run-item/SKILL.md`, `.claude/skills/syncing-docs/SKILL.md`, `AGENTS.md`.
- Test: `tests/test_item_gate.py`, `tests/test_check_spec_plan.py`, `tests/test_pr_gate.py`, `tests/test_item_board.py`.

## Task 1: the two files

Interfaces:
- `start` writes `"docs": 2` in a new item's state. An item without it is an old item.
- `spec_file(repo, item) -> Path`: `docs/design-docs/<item>.md` when the state has `docs: 2`, else `docs/superpowers/specs/<item>.md`. A missing state file means the old path.
- `page_file(repo, item) -> Path`: `docs/product-specs/<item>.html`.
- `page_problems(repo, item) -> list[str]`: missing page; or a missing part. The parts are elements with these ids: `picture` (containing an `<svg`), `done-when`, `risks`, `not-changing`, `pr-plan`.

Steps:
- [x] Write failing tests: `test_new_item_needs_both_documents`, `test_old_item_keeps_the_old_spec_and_needs_no_page`, `test_page_without_a_part_is_refused` (one case per id, plus a picture with no svg)
- [x] Implement in `spec_problems`; messages name the file and the missing part
- [x] `ITEM_PATHS` in `pr_gate.py` and `SPECS` in `check_spec_plan.py` cover the new folders, each with one new failing test first
- [x] Update the spec card text in `item_board.py` and its test
- [x] Commit

## Task 2: Ricardo's approval

Interfaces:
- `item_gate.py prompt`: reads the hook's JSON on stdin (`prompt`, `cwd`). The whole message, trimmed and case-insensitive, must match `approve` or `approved`, optionally followed by `it`, `this`, `the page` or an item id, optionally ending in `.` or `!`. Anything else: no output, exit 0. `UserPromptSubmit` also fires for subagent reports and scheduled prompts, which is why a match inside a longer text never counts.
- The item is the named one, else the branch's active item. A named item on another branch is refused with a printed reason.
- The page must exist and pass `page_problems`; otherwise print why and record nothing. On success, state gets `"approval": {"sha256": ..., "ts": ...}` and it prints `Approved by the user: <item>`, which the agent sees.
- `approval_problem(repo, item, state) -> str | None`: no approval, or the page changed since. Called by `spec_problems` for `docs: 2` items, so `begin build`, the commit gate and the PR gate all inherit it.
- `guard_shell` refuses `item_gate.py prompt` from a shell command, the same way as `log`.

Steps:
- [x] Write failing tests: `test_build_waits_for_the_users_approval`, `test_approval_messages` (accepted: `approve`, `Approved.`, `approve the page`, `approve m3-b2`; refused: `yes`, `do not approve`, `approve it later`, a subagent report that contains `approve m3-b2`), `test_changing_the_page_voids_the_approval`, `test_changing_the_design_keeps_the_approval`, `test_agent_cannot_record_an_approval`, `test_prompt_hook_survives_garbage`, `test_settings_register_the_prompt_hook`
- [x] Implement, register the hook in `.claude/settings.json`, run the sync script
- [x] Commit

## Task 3: templates, indexes and rules

- `page.html`: self-contained, no outside fonts or scripts, readable in light and dark, one screen-and-a-half at most. Parts in order: one-sentence idea, `picture`, `done-when` (a WHEN/SHALL table), `risks`, `not-changing`, `pr-plan`.
- `design.md`: goal, architecture and the rejected alternative, components, data flow, data changes, risks, failure cases, tasks with `- [x]` steps, acceptance with the command that proves each row, `## PR plan`.
- Each `index.md`: one table, `Feature | Status | What it does`. Statuses: `draft`, `approved`, `verified`. The old specs are named in one line as a folder, not listed.
- `writing-specs`: first ask the open questions, one at a time, and say what is wrong with the idea; then write both files from the templates; split any PR row over 400; show the page and stop.
- `run-item`: "approve it yourself" goes; the agent waits for Ricardo's approval message. Set the index to `approved` then, and to `verified` when the verify phase passes.
- `AGENTS.md`: a `## Never break` section at the top, at most 10 lines, made by moving existing rules up, not copying: threshold chosen on validation only; test files never opened by model-building sessions; every model fits its features on train only; seed 42 and byte-identical outputs; no `Gate-skip` unless Ricardo asks by name; no long or paid run without asking; no code before the page is approved. Update the Docs and Workflow rows that name the spec folder.

Steps:
- [x] Write failing tests: `test_page_template_passes_the_page_check` and `test_design_template_passes_the_plan_check`, so the templates and the gate cannot drift apart
- [x] Write the templates, the indexes and the text changes; run the sync script
- [x] Commit

## Acceptance

| Criterion | Proof |
|---|---|
| WHEN the page is not approved, the gate SHALL refuse the build | `uv run pytest -q tests/test_item_gate.py -k approval`, and the throwaway-repo run in Proof |
| WHEN the page changes after approval, the gate SHALL ask again | same file, `-k voids` |
| WHEN an agent tries to approve, the guard SHALL block it | same file, `-k agent_cannot` |
| WHEN the page lacks a part, the gate SHALL name it | same file, `-k part` |
| WHEN an item started before this change, the gate SHALL treat it as before | same file, `-k old_item` |
| Claude and Codex have the same rules | `python3 .github/scripts/sync_agents.py --check` exits 0 |

## Limits

- The guard catches mistakes, not deliberate evasion: it refuses a command that names `item_gate`, runs Python and has a bare `log` or `prompt` word (so `bash -c`, a copied script or `X=prompt` are refused, while `pytest -k prompt` and grep still run), but a program that builds those words in pieces is not caught. `python3 -m pytest … -k prompt` is refused too; use `uv run pytest`.
- The approval stores the page as it is when Ricardo sends the message, not when he read it. An agent edit made in between is the approved version; any later edit voids the approval.
- The approval lives in the gitignored item state, so CI and other clones cannot check it; the gate reads the working-tree page.
- OpenCode and other tools run no repo hooks. There the agent records Ricardo's `approved` with `item_gate.py approve <item>`, as `run-item` tells it; that is trust in the skill, not enforcement, because nothing stops the agent running it unasked.
- The gate checks that the page has its parts, not that they are true.

## ML review (ml-science-discipline, ml-decision-review)

No data, split, model, threshold or result changes, so no check in either skill applies. Verdict: Accept.

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 1 `stage1-spec` | Both documents, and no code before the approval | 300 |
| 2 `stage1-spec-b` | CI fails a design with a PR over 400 lines, or an index that does not match the files | 250 |
| 3 `stage1-spec-c` | The doc-gardening agent: a script lists specs older than their code, the agent opens a PR to fix them | 250 |
