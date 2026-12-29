# Workflow on the Kanvas board, moment 2: the item's own plan

> **For agentic workers:** REQUIRED SUB-SKILL: use subagent-driven-development, one Sonnet subagent per task. Steps use `- [ ]` for tracking.

**Goal:** once an item's spec check passes, the board shows the item's real build plan: one card per `Task N` heading of the spec, each listing its steps and how many are ticked. Code does every update.

**Architecture:** `item_board.py` (moment 1, merged in PR #49) gains a plan step inside `sync`. It runs only after the spec phase has passed, reads `docs/superpowers/specs/<item>.md` in the item's checkout, and compares the spec with the board: it proposes missing task cards, edits task cards that are still proposals, and starts and finishes approved ones. Like moment 1 it is replayable: running it twice, late or after a failure gives the same board.

**Tech stack:** Python 3.9 stdlib (system `python3`), Kanvas CLI 0.4.0, pytest.

## Why and problem

Ricardo: "after the spec I see the whole process, the whole workflow that we are going to do." Today the `2 Build` card says only which skills the build calls. A real spec has much more: `docs/superpowers/specs/m5-b1.md` (in the m5-b1-2 worktree) has `## Task 1: Shared Model Loading and Inference Utilities` to `## Task 5: Plan criteria the first spec missed`, with 13, 10, 10, 3 and 4 `- [ ]` steps. None of that is on the board.

## Not changing

- **What any gate requires, prints or returns.** `item_gate.py` is not edited. The plan step runs inside the background `item_board.py`, after the gate has decided.
- **The six phase cards of moment 1**, their titles, notes and finish rules. Only the Build card's description (while a proposal) and its dependencies change.
- **Kanvas.** Approved cards are changed only through `note`, `start` and `finish`, never through `edit`: Kanvas lets agents edit proposals only ("only a human can change it now").
- **`kanvas.json` stays tracked.** Untracking it is Ricardo's decision; the PR says so.
- **The spec format.** Code reads the headings and checkboxes specs already have.

## Global constraints

- Python 3.9 syntax, stdlib only. `ruff check .` and `ruff format --check .` pass.
- Every board write goes through `kanvas.py`, with `-b <board>` and `--as item-gate`.
- Never approve, reject, or turn on YOLO.
- Edit only `.claude/` and `tests/`, then run `python3 .github/scripts/sync_agents.py`.
- Tests and demos use boards in temporary folders. Never touch another worktree, a real board, or port 8765.
- No new `.md` file beyond this spec and `docs/reviews/kanvas-workflow-2.md`. No `Gate-skip`.

## Behaviour

### Reading the spec

- A task is a heading line `## Task N: title` or `### Task N: title` (N an integer). Its steps are the checkbox lines (`- [ ] text`, `- [x] text`, `- [X] text`, any indent) after it and before the next heading of level 1 to 3.
- Lines inside fenced code blocks (between lines starting, after any leading spaces, with three backticks) are ignored, headings and checkboxes alike.
- A spec with no Task heading has one plan: every checkbox line outside code blocks.
- The plan is read only after a `spec` pass is recorded in `.claude/state/board/<item>.jsonl`, and on every sync after that, so a changed spec is seen at the next gate command or Skill/Agent call.

### Cards

- Title: `<ITEM LABEL>: 2.N <task title>`, e.g. `M5 B1: 2.1 Shared Model Loading and Inference Utilities`. A card belongs to task N when it was made by `item-gate` and its title starts with `<ITEM LABEL>: 2.N ` (so a renamed task keeps its card).
- Description: the line `K of M steps ticked`, a blank line, then the steps as a Markdown checklist with their ticks, in spec order.
- Dependencies: task 1 depends on the `1 Spec` card; task N on task N-1's card (or the Spec card if that one is gone). The `2 Build` card gets a dependency on the last task card, so Build starts only after every task is done, and the YOLO on `6 PR` reaches every task card.

### Propose: one click at most

| Situation when the plan step runs | Result |
| --- | --- |
| Every phase card is still a proposal and no card has YOLO ("not clicked") | Propose the missing task cards in one `batch`, then `depend` Build on the last one. One click on `6 PR` approves the six phase cards and every task card |
| Some card of the item is approved or has YOLO ("clicked") | Propose nothing. One note on the Build card, `Plan:` followed by one line per task without a card (`Task N: title (M steps)`); the note text is its identity, so it is added once |
| A task number was proposed once and its card is gone | A person removed it: never proposed again. Each proposal writes `{"phase": "task-N", "ts": ...}` to the jsonl |
| No Task heading | No new card. The Build card shows the step list: in its description while a proposal; once approved, one `Plan:` note with the step texts |

### Keep up with the spec

- A task card still proposed: `edit` its title and description when they differ from the spec. Progress shows as a changing `K of M steps ticked`. No note.
- A task card approved: the description can no longer change. When the step texts (ticks ignored) differ from the last plan shown (the description, or the latest `Spec changed.` note), add one note `Spec changed. Steps now:` with the step list without ticks. A tick alone never adds a note.
- A task removed from the spec: a proposal is withdrawn (`withdraw`); an approved card is treated as complete (finished with `Removed from the spec.`), so Build is not blocked forever.

### Start and finish

Inside the moment-1 replay, right after the spec card is handled and before the build card:

- A task card in todo whose dependencies are done is started, only once the build phase has begun.
- A task card in doing whose task has every step ticked (or was removed) is finished with the summary `All M steps ticked.` (or `Removed from the spec.`). This repeats down the chain in the same run, so a fully ticked spec finishes every task card at once.
- An approved task card in doing that does not finish: when its tick count differs from the last count shown (the latest note `K of M steps ticked`, or else the first line of its description), add the note `K of M steps ticked`. Several ticks between two syncs give one note, so notes follow sync events, not ticks. Found in verify: without it, an approved card kept the count it had at the click (a done card read `5 of 13 steps ticked`).
- A waiting card (a person's open question or change request, moment-1 `waiting`) gets no note, edit or move.
- When the item has no task card (no Task heading, or the plan came after the click), the Build card's finish summary gains a line `K of M steps ticked.` counting every step of the spec.

### Failure

As in moment 1: any error stops this run, is written to the log, and the next event tries again. An unreadable or missing spec means no plan step this run.

## Files

| File | Change |
| --- | --- |
| `.claude/hooks/item_board.py` | `read_plan`, `plan_text`, `sync_plan`, task start/finish in `replay`, Build finish line |
| `.claude/skills/run-item/SKILL.md` | The click approves the task cards too; the board shows the plan after the spec check |
| `tests/test_item_board.py` | New tests below |
| `.agents/skills/run-item/SKILL.md` | Generated by `sync_agents.py` |

### Interfaces (all in `item_board.py`)

- `read_plan(text: str) -> list`: list of `(n: int, title: str, steps: list[(ticked: bool, text: str)])`, in file order. With no Task heading: one entry `(0, "", steps)`. Empty list when the spec has no checkbox at all.
- `plan_text(steps) -> str`: the description: `K of M steps ticked`, blank line, checklist with ticks.
- `task_card(cards_by_title, item, n)`: the item-gate card for task N, or None (title prefix rule above).
- `sync_plan(repo, item, board, rows) -> None`: the propose / keep-up part; returns at once when `rows` has no `spec` pass or the spec file is missing.
- `replay` handles the task cards between spec and build; `summary` gains the step line when the item has no task card.

## Tasks

### Task 1: read the plan

Files: `.claude/hooks/item_board.py`, `tests/test_item_board.py`.

- [x] Write the failing tests: `test_read_plan_finds_tasks_and_their_steps` (two `##`/`###` Task headings with mixed ticks, a non-task `##` heading after them ending task 2, a fenced block holding a fake `## Task 9` heading and a checkbox, both ignored); `test_read_plan_without_tasks_lists_every_step` (one entry with n 0); `test_plan_text_counts_ticks` (`2 of 3 steps ticked` then the checklist). Run them and see them fail.
- [x] Write `read_plan` and `plan_text`. `uv run pytest -q tests/test_item_board.py -k plan` passes.

### Task 2: propose the task cards and keep them up to date

Files: the same. Tests write a spec into the item's checkout (`where`), record a spec pass with `play`, and run `item_board.py`.

- [x] Write the failing tests:
  - `test_spec_pass_proposes_one_card_per_task`: three proposed task cards `M5 B1: 2.1 ...` to `2.3`, in order, task 1 depending on the Spec card and each next one on the one before; Build depends on task 3; descriptions show `0 of N steps ticked` and the steps.
  - `test_no_task_cards_before_the_spec_passes`.
  - `test_one_click_approves_everything`: after the proposals, `click_yolo` (approves every proposal, YOLO on PR) leaves no proposal of the item.
  - `test_after_the_click_the_plan_is_one_note_on_build`: click first, then the spec pass: no task card; exactly one `Plan:` note on Build naming each task; a rerun adds nothing.
  - `test_spec_without_tasks_puts_the_steps_on_build`: description while proposed; one `Plan:` note after the click.
  - `test_ticks_update_a_proposal_without_notes`: tick two steps, sync: the description says `2 of N steps ticked`; no note on any task card.
  - `test_changed_spec_updates_the_cards`: before the click a renamed task, a new task 4 and a removed task 3 give an edited title, a new card linked into the chain with Build depending on it, and a withdrawn card; after the click a changed step adds one `Spec changed.` note, and a tick adds none.
  - `test_removed_task_cards_are_not_proposed_again`.
- [x] Write `task_card`, `sync_plan`, and call it from `sync` after the six cards are proposed and before `replay`.
- [x] `uv run pytest -q tests/test_item_board.py` passes.

### Task 3: task cards move with the ticks

Files: the same.

- [x] Write the failing tests:
  - `test_task_cards_finish_when_every_box_is_ticked`: after the click and `begin build`: task 1 doing; tick all of task 1: task 1 done (summary `All N steps ticked.`), task 2 doing; tick everything: all task cards done and Build doing; after `check build`, Build done.
  - `test_removed_approved_task_does_not_block_build`.
  - `test_no_move_on_a_card_waiting_for_a_person`: an open `Question:` note on a doing task card keeps it doing even when all its boxes are ticked.
  - `test_build_summary_counts_steps_without_tasks`.
- [x] Add the task start/finish to `replay` and the step line to `summary`.
- [x] `uv run pytest -q tests/test_item_board.py tests/test_item_gate.py` passes, with `tests/test_item_gate.py` unchanged.
- [x] Verify fix: `test_approved_card_shows_progress_once_per_sync` (two ticks then one sync add one `2 of N steps ticked` note; a rerun adds none; the finishing sync adds no count note), then the progress note in `replay`.

### Task 4: the skill text and the Codex copy

- [x] In `run-item/SKILL.md`: the spec phase says the board then shows one Build card per Task, and that the one YOLO click on the PR card approves them too; the build phase says ticking steps moves the cards, so tick each step as it is done.
- [x] `python3 .github/scripts/sync_agents.py`, then with `--check`: exit 0. Full suite, `ruff check .`, `ruff format --check .` pass.

## Acceptance criteria

| # | Criterion | Proof |
| --- | --- | --- |
| 1 | After the spec check, one Build card per Task heading, in order, each listing its steps | `test_spec_pass_proposes_one_card_per_task`, `test_read_plan_finds_tasks_and_their_steps`, throwaway-board output |
| 2 | Progress is shown by code (`K of M steps ticked`) and a card finishes when all its boxes are ticked | `test_ticks_update_a_proposal_without_notes`, `test_task_cards_finish_when_every_box_is_ticked` |
| 3 | No Task heading keeps one Build card with the step list | `test_spec_without_tasks_puts_the_steps_on_build`, `test_build_summary_counts_steps_without_tasks` |
| 4 | A changed spec is followed; removed cards stay removed | `test_changed_spec_updates_the_cards`, `test_removed_task_cards_are_not_proposed_again`, `test_removed_approved_task_does_not_block_build` |
| 5 | No note per tick | `test_ticks_update_a_proposal_without_notes`, the tick part of `test_changed_spec_updates_the_cards` |
| 6 | One click at most, never waited for | `test_one_click_approves_everything`, `test_after_the_click_the_plan_is_one_note_on_build` |
| 7 | The board never changes a gate result | `tests/test_item_gate.py` unchanged and passing; `item_gate.py` not in the diff (`git diff --stat main...HEAD -- .claude/hooks/item_gate.py` prints nothing); moment-1 `test_gate_result_is_the_same_without_a_working_board` passes |
| 8 | Codex copy in sync | `sync_agents.py --check` |

## Proof

- **Before:** on `main`, a spec pass with `m5-b1.md`'s headings on a throwaway board gives only the six phase cards.
- **After:** the same run prints the task cards; then the click, ticks and `check build` print them moving to done. Board output captured with `kanvas.py list` on the throwaway board.
- **It did not work if** a task is missing or out of order, a tick adds a note, a second click is needed, a gate output differs, or a real board changes.
- **Break it on purpose:** make `read_plan` keep fenced lines; `test_read_plan_finds_tasks_and_their_steps` must fail.
- **Control:** No control: no model or data claim.

## Known limits

- After the click, Kanvas freezes a card's description, so its count and boxes stay as they were at the click; the live count is then the latest `K of M steps ticked` note.
- If Ricardo clicks between the `batch` and the `depend` of the proposal (milliseconds), the new cards stay proposals and need a second click.
- Two Task headings with the same number share one card.
- After the click, renaming a task adds a new `Plan:` note.
- Ticks are seen at the next gate command or Skill/Agent call, not at the moment of the edit.
- With `kanvas.json` tracked, moment 1's limits still apply (item in the main checkout shows nothing; updates leave the main board uncommitted). Untracking is Ricardo's decision.

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 1 | Moment 2: one Build card per spec Task, with live progress (about 130 lines in `.claude/hooks/item_board.py`, 270 in `tests/`) | 400 |
