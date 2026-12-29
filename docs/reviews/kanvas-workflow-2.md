# kanvas-workflow-2: reviews before the PR (moment 2)

Item: after the spec check, the board shows one Build card per `Task N` heading of the item's spec, with its steps and a tick count (`.claude/hooks/item_board.py`). Workflow tooling only. Date 2026-12-16.

Judge reviewed commit: 0b1f094

## Verdicts

| Decision | Self-review (`ml-decision-review`) | Judge (`ml-judge`, fresh context) | Code reviewer (`code-reviewer`) |
| --- | --- | --- | --- |
| No data, training, evaluation, threshold or result change | Accept: checks A–J do not apply | Accept: the diff touches none of `data/ results/ src/ scripts/ models/ notebooks/` | — |
| The board never blocks a gate or changes its result | Accept: `item_gate.py` not in the diff | Accept; after the fix, the gate-independence test also runs the task path | No issue; `item_gate.py` unchanged, errors stay in the background process |
| Build matches the spec | Accept | Accept with caveats (below), re-checked at 0b1f094 | 9 of 11 mutations caught at 93e6d47; both survivors now have tests |

The reviewers do not disagree. The code reviewer found the one real bug (finding 1); the judge found the test gap (finding 3).

## Findings and outcome

| # | Finding | Source | Outcome |
| --- | --- | --- | --- |
| 1 | If `kanvas depend` fails once after the batch, Build never links to the last task card; the task cards then sit outside the PR card's YOLO chain | code reviewer, confirmed by forcing one failure | **Fixed** in 0b1f094: the link is repaired on the next sync (`test_build_link_is_repaired_on_the_next_sync`, bites) |
| 2 | A crash between the batch and the jsonl record could propose the cards twice | code reviewer, not run | **No change**: a task that has a card is never proposed again, whatever the record says |
| 3 | The gate-independence test used a spec with no Task heading, so the new path never ran against a broken board | judge | **Fixed**: that test now writes a two-Task spec; assertions unchanged |
| 4 | A spec that loses all its Task headings left task proposals blocking Build | code reviewer, not run | **Fixed**: they are withdrawn (`test_spec_that_loses_its_tasks_withdraws_their_proposals`) |
| 5 | Indented code fences were not recognised | code reviewer, confirmed | **Fixed** (`test_read_plan_ignores_indented_fences`) |
| 6 | No test for "task cards wait for the build phase" or for "no step line in the Build summary when task cards exist" (2 surviving mutations) | code reviewer | **Fixed**: two tests; the first bites on the guard |
| 7 | Two Task headings with the same number share one card; after the click a renamed task adds a new `Plan:` note | code reviewer, confirmed | **Known limit**, in the spec |
| 8 | `~~~` fences and an unclosed fence are not handled | judge | **Known limit**: specs here use three backticks; an unclosed fence hides the tasks after it |
| 9 | Errors in the background process are swallowed | judge | **Accepted, by design**: the gate must not see them; each run writes its error line to `.claude/state/board/<item>.log` and the next event retries |
| 10 | Found in verify, before the reviews: after the click Kanvas froze a card's description, so a done card read `5 of 13 steps ticked` | self, throwaway-board demo | **Fixed** in 06183ca and 93e6d47: an approved card gets a `K of M steps ticked` note when its count changed since the last one shown |

## Evidence at 0b1f094

Throwaway-board demo (`capture.sh`, run `20261216-180645-93680`, step `board-head`, exit 0): with the m5-b1 spec unticked, the spec check proposes `M5 B1: 2.1` to `2.5` with 13, 10, 10, 3 and 4 steps; one click on `6 PR` approves all eleven cards; ticks move them to done; Build finishes after `check build`. On `main` (`board-main`) the same run gives only the six phase cards. Break it on purpose (`all` → `any` in the finish check): card 2.2 went to done at 4 of 10 boxes; restored, the output is byte-identical to the first run.

## Gate at review time

`uv run pytest -q tests/test_item_board.py tests/test_item_gate.py`: 133 passed (judge and fix agent, at 0b1f094). Full suite at d9e060f: 887 passed, 31 skipped (raw Bitext not downloaded; unrelated). `ruff check`, `ruff format --check` and `sync_agents.py --check`: pass.
