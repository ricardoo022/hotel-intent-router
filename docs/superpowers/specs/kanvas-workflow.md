# Workflow on the Kanvas board: implementation spec

> **For agentic workers:** REQUIRED SUB-SKILL: use subagent-driven-development, one Sonnet subagent per task. Steps use `- [ ]` for tracking.

**Goal:** when `run-item` starts an item, the Kanvas board shows the item's six phases, with the skills and agents each one uses, and then follows the work live. Code does every update.

**Architecture:** `item_gate.py` stays the only judge of a phase. After it has decided, it starts a separate background process, `item_board.py`, and never waits for it. That process reads the gate's own records and brings the board up to date through the Kanvas CLI. It always compares "what happened" with "what the board shows", so running it twice, late or after a failure gives the same board.

**Tech stack:** Python 3.9 stdlib (system `python3`), Kanvas CLI 0.4.0, pytest.

## Why and problem

Ricardo asked: "when I call that skill, I want to see the whole workflow for this item". Today the gate knows every phase and every skill call (`.claude/state/`), but a person cannot see them. The board shows one card per plan item, such as `G-01 M5 B1: package the model and time it`, with nothing about what is happening inside.

## Two moments, two PRs

1. **This PR.** `start` shows the six phases, each with what the agent does, its skills and agents, and its output. Then each phase moves as the gate moves.
2. **Next PR.** When the spec check passes, the Build part shows the real plan of this item, one card per `Task N` heading. Design below, under "Moment 2".

## Not changing

- **What any gate requires, prints or returns.** The board is started after the decision, in another process, with its output sent away from the gate.
- **The item state file's meaning.** `start` adds one field (`board`); the gate never reads it. Passes go to a separate append-only file, because writing the state file from `check` could overwrite a `begin` running at the same moment.
- **`kanvas.json` stays tracked.** Untracking it is Ricardo's decision (see "Known limits").
- **The Kanvas CLI and existing cards.** No edit, note or link on a plan card such as G-01.
- **Items started before this change.** They have no `board` field, so they never appear half way through. This item is one of them.

## Global constraints

- Python 3.9 syntax, stdlib only. `ruff check .` and `ruff format --check .` pass.
- Every board write goes through `kanvas.py`, with `-b <board>` and `--as item-gate`. Reading `kanvas.json` is allowed.
- Never approve, reject, or turn on YOLO. (YOLO is Kanvas's "approve this card and everything before it" switch; only a person turns it on.)
- Edit only `.claude/`, then run `python3 .github/scripts/sync_agents.py`.
- Tests and demos use boards in temporary folders. Never run `item_gate.py start` in this repository, never touch another worktree, never use port 8765.
- No new `.md` file. No `Gate-skip`.

## Behaviour

### Which board

- One board for all worktrees: `kanvas.json` in the main checkout, the parent of `git rev-parse --path-format=absolute --git-common-dir`. If that folder is not named `.git`, or the file does not exist, the board is off.
- `kanvas.json` is tracked, and `record-gate` and `check commit` fail on uncommitted tracked changes. So a write must never make an item's checkout dirty. The write is allowed only when one of these holds:
  1. `kanvas.json` is not tracked in the main checkout.
  2. The item runs in another worktree, and either the main checkout's `kanvas.json` already has uncommitted changes, or no item is tracked on the main checkout's current branch.
- Otherwise the board is off for that moment, and the script says why. The next event tries again and catches up.

| Case | Result |
| --- | --- |
| Item in a worktree, main checkout on `main` | Board on |
| Item in the main checkout itself | Board off while `kanvas.json` is tracked |
| Main checkout on a branch with its own item, board clean | Board off until that changes |
| Main checkout switches to a branch without the board or the cards | Nothing is written and nothing is proposed again; updates resume when it switches back |
| Two worktrees write at once | Kanvas's own lock file orders the writes; each item also has its own lock |

### The six cards

- Group: the item in capitals with spaces, such as `M5 B1` (`kanvas-workflow` gives `KANVAS WORKFLOW`). Prefix: the item's letters and digits in capitals when that is 1 to 6 characters starting with a letter and free on the board (`M5B1`, so the cards are `M5B1-01` to `M5B1-06`); otherwise Kanvas picks one.
- Titles: `M5 B1: 1 Spec`, `2 Build`, `3 Verify`, `4 Review`, `5 Commit`, `6 PR` after the same start. Each depends on the one before.
- Description: what the agent does (one sentence), `Skills:`, `Agents:`, `Output:`. Skill and agent names come from the gate's own lists, imported from `item_gate.py`, so they cannot drift. The build line says "one of" for `BUILD_ANY`. Verify says `validate-data` is added when data or results change. Commit has no skills and says so.
- If a card on the board has a title starting with `M5 B1:` and was not made by `item-gate`, every description ends with `Plan card: G-01`. The plan card says what and why; the six cards say how. They are not linked by a dependency: linking would pull the PR card under the plan card's YOLO, and it would then skip review.
- A card is found by its exact title, made by `item-gate`. If the six cards were proposed once and some are gone, a person removed them: they are not proposed again.

### Following the work

For each phase in order, with the card that shows it:

| Event | Board |
| --- | --- |
| `begin <phase>` | Note `Phase started`, and the card goes to doing if it was approved |
| Skill or Agent call logged | Note `Called writing-specs`; the second call is `Called writing-specs (2)` |
| `check <phase>` passes, or `begin` of a later phase proves it passed | The card is finished with a summary |

- A call belongs to the last phase that began before it. A call made before any phase is ignored.
- The note text is the identity: a note already on the card by `item-gate` is not added again. So repeated `start`, `begin`, `check` and `status` add nothing.
- Finish summary: `Passed the <phase> check.`, then the phase's output, then the distinct calls with counts.
- Cards that are done or in review get no more notes. A later failing `check` does not move a card back.
- **Before approval** the cards stay in Proposed, and notes still appear on them, so the work is visible at once. The agent never waits.
- **Catching up.** Every event replays everything missing, in order. After Ricardo's click, the next event moves the finished phases to done and the current one to doing. `status` also updates the board, and `python3 .claude/hooks/item_board.py <item>` does it in the foreground and prints the result.
- **A person is talking on the card.** No note goes on a card with an open `Changes requested:` or `Question:` note, because Kanvas would count ours as the answer. The notes come later.
- **Sent back.** When a person sends a card back (`Sent back:` note), only a `check` that passes after that moment can finish it again.

### The click

One click: YOLO on the `6 PR` card. Phases 1 to 5 then go straight to done, and PR goes to review. `run-item` asks for it with the spec summary, after the spec check, and does not wait. An earlier click works in this PR too.

### Failure

The background process has no effect on the gate: no shared output, no exit code read, own session. Each Kanvas command has a 15 second limit. On the first error the process stops, writes one line to its own log, and the next event tries again.

### Codex and OpenCode

Phases come from gate commands, so they show for every agent. Skill and agent notes need the `Skill|Agent` hook, which runs in Claude Code. Codex's sandbox may also refuse writes outside its folder; the board then stays behind until an agent that can write runs `status`.

## Moment 2 (next PR, not built here)

Tested on a throwaway board on 2026-12-16 with three cards plus two build cards added later:

| When Ricardo clicks | Result |
| --- | --- |
| After the spec check, with build cards already there | One click approves all of them |
| Before the spec check | Kanvas keeps the new cards as proposals and Build is blocked: a second click is needed |

Design: when the spec check passes, code reads the `## Task N` or `### Task N` headings and proposes one card per heading, between Spec and Build, with the steps in its description. A card finishes when all its boxes are ticked. With no Task heading, the Build card gets the step list. If Ricardo already clicked, no cards are added: the plan goes on the Build card as one note, so one click is always enough. Kanvas allows editing only proposals, so an approved card shows progress in a note when a task finishes, not as a changing "7 of 13" in the description. A changed spec edits the cards that are still proposals, adds new tasks, and adds one note to an approved card whose steps changed.

## Files

| File | Change |
| --- | --- |
| `.claude/hooks/item_board.py` | New. Finds the board, proposes the cards, replays events |
| `.claude/hooks/item_gate.py` | `start` writes `"board": true`; new `nudge_board`; called by `log`, `start`, `begin`, `check`, `status` |
| `.claude/skills/run-item/SKILL.md` | Say where the board is and when to ask for the click |
| `tests/test_item_board.py` | New |
| `.codex/hooks/*`, `.agents/skills/run-item/SKILL.md` | Generated by `sync_agents.py` |

### Interfaces

In `item_gate.py`:

- `nudge_board(repo, item, passed=()) -> None`: returns at once when the item is unknown or its state has no true `board`. Appends one line `{"phase": str, "ts": float}` per passed phase to `.claude/state/board/<item>.jsonl`, then starts `item_board.py <item>` (the file next to this one) with `subprocess.Popen`, working folder `repo`, all three streams to `/dev/null`, `start_new_session=True`. Swallows every `Exception`. Never waits.
- `cmd_log` calls it for `active_item(repo, current_branch(repo))` after writing the call. `cmd_start` calls it on both OK paths. `cmd_begin` passes every earlier phase. `cmd_check` passes the phase, only on success. `cmd_status` passes nothing.

In `item_board.py` (imports `item_gate`):

- `board_file(repo) -> (Path or None, str)`: the board, or None and the reason it is off.
- `proposals(item, board) -> dict`: the batch for `kanvas.py batch`.
- `sync(repo, item) -> str`: brings the board up to date and returns one line: either `board off: <reason>`, or the board path, each card's ID and state, and, while the PR card is a proposal, `Turn on YOLO on <ID> to approve all six.`
- `main(argv) -> int`: holds an exclusive `fcntl.flock` on `.claude/state/board/<item>.lock` during `sync`, prints the line, and writes it to `.claude/state/board/<item>.log`. Exit 0, or 1 on an error.
- The "cards were proposed" record is a line `{"phase": "proposed", "ts": ...}` in the same jsonl.

## Tasks

### Task 1: the board script shows the six phases

Files: `.claude/hooks/item_board.py`, `tests/test_item_board.py`. Tests run the real scripts and the real `kanvas.py` in a temporary repository with a main checkout on `main`, a linked worktree on a feature branch and a tracked `kanvas.json`. Helper `click_yolo` edits the temporary board the way the browser's `yoloOn` does.

- [x] Write these tests and see them fail:
  - `test_start_shows_six_linked_phases_with_their_skills`: six proposed cards in order, each depending on the one before; every name in `SPEC_CALLS`, `BUILD_CALLS`, `BUILD_ANY`, `VERIFY_CALLS`, `REVIEW_CALLS` and `PR_CALLS` is in the right card's description; the board changed is the main checkout's, and the worktree's own `kanvas.json` is untouched.
  - `test_repeated_sync_changes_nothing`: a second run leaves the file byte-identical.
  - `test_cards_a_person_removed_do_not_come_back`.
  - `test_plan_card_is_named_and_untouched`.
  - `test_board_off_when_a_write_would_dirty_an_items_checkout`: parametrised: item in the main checkout; main checkout on another item's branch with a clean board; each leaves the file unchanged and prints `board off`. The same cases with `kanvas.json` untracked, or already modified for the second, write.
- [x] Write `board_file`, `proposals`, `sync` (proposal part) and `main`.
- [x] `uv run pytest -q tests/test_item_board.py` passes.

### Task 2: the cards follow the gate

Files: the same, plus `.claude/hooks/item_gate.py`.

- [x] Write these tests and see them fail:
  - `test_notes_show_before_approval_and_catch_up_after_the_click`: events on proposals add notes and change no column; after `click_yolo`, one run gives Spec done, Build doing.
  - `test_whole_item_ends_with_pr_in_review`: phases 1 to 5 done, PR in review, finish summaries name the calls.
  - `test_repeated_calls_are_counted_once_each`: two calls give two notes; a rerun adds none.
  - `test_no_note_answers_a_persons_request`: with an open `Changes requested:` note nothing is added; after an agent's answer the notes arrive.
  - `test_sent_back_card_needs_a_new_pass`.
  - `test_gate_events_reach_the_board`: through the real `start`, `begin` and `log` commands, waiting up to 10 s for the background process.
  - `test_gate_result_is_the_same_without_a_working_board`: for a missing, invalid, read-only and locked board, `start`, `begin`, `check` and `status` give the same exit code, stdout and stderr as with a working board, and the locked case returns in under 2 s.
  - `test_items_started_before_the_board_are_left_alone`.
- [x] Write the replay part of `sync`, and `nudge_board` with its five call sites.
- [x] `uv run pytest -q tests/test_item_board.py tests/test_item_gate.py` passes, with no change to `tests/test_item_gate.py`.

### Task 3: the skill text and the Codex copy

- [x] In `run-item/SKILL.md`: step 0.3 says the six phases appear on the main checkout's board; the end of the spec phase asks the user, with the 5-line summary, to turn on YOLO on the PR card, gives the ID from `python3 .claude/hooks/item_board.py <item>`, and says not to wait; the limit for Codex and OpenCode in one line.
- [x] Run `python3 .github/scripts/sync_agents.py`, then with `--check`: exit 0.
- [x] Full suite, `ruff check .`, `ruff format --check .` pass.

## Acceptance criteria

| # | Criterion | Proof |
| --- | --- | --- |
| 1 | `start` shows six linked phases with their skills, agents and output | `test_start_shows_six_linked_phases_with_their_skills`, screenshot |
| 2 | Begin, calls and checks move the cards by code, through the CLI | `test_gate_events_reach_the_board`, `test_whole_item_ends_with_pr_in_review` |
| 3 | Work shows before approval; one click catches up; nothing waits | `test_notes_show_before_approval_and_catch_up_after_the_click` |
| 4 | Repeats make no duplicates; removed cards stay removed | `test_repeated_sync_changes_nothing`, `test_repeated_calls_are_counted_once_each`, `test_cards_a_person_removed_do_not_come_back` |
| 5 | Plan cards are named, not changed | `test_plan_card_is_named_and_untouched` |
| 6 | The board never changes a gate result | `test_gate_result_is_the_same_without_a_working_board`, `test_board_off_when_a_write_would_dirty_an_items_checkout`, `tests/test_item_gate.py` unchanged |
| 7 | The Codex copy is in sync | `sync_agents.py --check` |

## Proof

- **Before:** on `main`, the same gate commands leave a throwaway board empty.
- **After:** a full item on a throwaway board: the printed cards after `start`, before and after the click, and at the end, plus a browser screenshot on another port with its own `KANVAS_STATE_DIR`.
- **It did not work if** any card is missing, any gate output differs, or any real board changes (checksums before and after).
- **Break it on purpose:** remove the "already on the card" test for notes; the rerun must then add duplicates.
- **Control:** no control: no model or data claim.

## Known limits

- With `kanvas.json` tracked, an item run in the main checkout itself does not show on the board, and updates leave the main checkout's board uncommitted, which can block a pull or a branch switch there. Moving the board out of git would remove both. That is Ricardo's decision. Options: (A) untrack `kanvas.json`, recommended: one shared board, no dirty checkout, but its history is no longer in git; (B) make the gate ignore `kanvas.json`: fixes the gate only; (C) leave it.
- The board catches up at the next gate command or skill call, not at the moment of the click.
- A card whose title is changed by a person is no longer updated.

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 1 | Moment 1: the six phases, live (about 200 more lines in `.claude/hooks/`) | 300 |
| 2 | Moment 2: the item's own plan, one card per Task (about 120 more lines in `.claude/hooks/`) | 200 |
