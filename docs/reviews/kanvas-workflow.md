# kanvas-workflow: reviews before the PR (moment 1)

Item: the run-item phases appear as six linked cards on the Kanvas board (`.claude/hooks/item_board.py`, `nudge_board` in `.claude/hooks/item_gate.py`). Workflow tooling only. Date 2026-12-16.

Judge reviewed commit: 72e05f3

## Verdicts

| Decision | Self-review (`ml-decision-review`) | Judge (`ml-judge`, fresh context) | Code reviewer (`code-reviewer`) |
| --- | --- | --- | --- |
| No data, training, evaluation, threshold or result change | Accept: checks A–J do not apply | Accept: `git diff main...HEAD --name-only` touches none of `data/ results/ src/ scripts/ models/ notebooks/` | — |
| The board never blocks a gate or changes its result | Accept (check K, reproducibility) | Accept with caveats A, B, C | No critical issue; 8 mutations, 7 caught before the fix, 8 after |
| Spec matches the build | Accept | Accept with caveats (settings.json not in the spec) | Every criterion has a named test; screenshot part of criterion 1 is not deterministic |

The two reviewers do not disagree; the code reviewer found one test gap the judge did not.

## Findings and outcome

| # | Finding | Source | Outcome |
| --- | --- | --- | --- |
| 1 | Removing the dependency check in `item_board.replay` left every test passing | code reviewer, mutation run | **Fixed** in 72e05f3: `test_a_phase_waits_for_the_one_before_it` fails on that mutation (judge re-ran it) |
| 2 | `.claude/settings.json` turns pstack on; the spec's file table does not list it | judge, code reviewer | **Kept, stated in the PR.** The coordinator asked for it in this PR: the run-item phases call pstack skills, and without the plugin the verify phase could not run |
| 3 | The board writes the main checkout's tracked `kanvas.json`; if the main checkout later switches to a branch with its own item, that item's `record-gate` sees a dirty file (caveat A) | judge, read only | **Known limit**, already in the spec. Real fix (untrack `kanvas.json`) is Ricardo's call, later |
| 4 | Each Skill or Agent call starts a detached process that waits on a per-item lock with no timeout (caveat B) | judge, code reviewer, read only | **Accepted**: detached, never read by the gate; each Kanvas call is cut after 15 s |
| 5 | The `proposed` record is written after the batch call; a crash between them could propose twice (caveat C) | judge, read only | **Accepted**: the existing-cards check covers it |
| 6 | Sent-back time has one-second resolution; a pass in the same second could finish a sent-back card | code reviewer, not run | **Accepted**: needs a person and the gate inside one second |
| 7 | Criterion 6 says `tests/test_item_gate.py` is unchanged, but no test checks that | code reviewer | **Proof added**: `git diff --stat main...HEAD -- tests/test_item_gate.py` prints nothing |

## Gate at review time

`uv run pytest -q`: 870 passed, 31 skipped (raw Bitext not downloaded; unrelated). `ruff check`, `ruff format --check` and `sync_agents.py --check`: pass. Run by the code reviewer in a temporary worktree, at 44d0034; `tests/test_item_board.py` re-run at 72e05f3: 24 passed.
