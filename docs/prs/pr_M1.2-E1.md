# M1.2 E1: merge `add_to_reservation` into `change_hotel_reservation` (23 intents)

## What and why
The B2 blind label check (haiku, 50 validation messages, 48/50 agree) gave `change` to an extension ("instead of leaving on the 9th we'd like to leave on the 11th"). The guide said `add_to_reservation`. The user judged that such messages are both, so the two intents are merged: Bitext `add_night` now maps to `change_hotel_reservation`, and there are 23 intents.

**Known limitation:** the decision rests on one blind-check case plus the user's judgement. How often a model confuses the two was not measured (that option was offered and declined).

## What changed

| Area | Change |
|---|---|
| Label map | `add_night` → `change_hotel_reservation`; 23 intents (`src/hotel_router/labels.py`) |
| Bitext outputs | Rebuilt; two runs are byte-identical |
| Docs | The guide, plan, spec, audit, CLAUDE.md and README say 23. Old decisions get "superseded" notes instead of rewrites |
| Notebooks 05–08 | Marked as frozen evidence taken on 24 intents; not re-run (user decision) |
| Synthetic set sizes | 10 / 20 per intent kept: validation 230 + 50 off-list, test 460 + 100 off-list (user decision) |

## Old vs new counts

| | Before (24 intents) | After (23 intents) |
|---|---|---|
| Rows kept after near-copy removal | 16,805 | 16,805 (**0 extra removed**) |
| Train / val / test | 13,444 / 1,680 / 1,681 | 13,444 / 1,680 / 1,681 |
| `change_hotel_reservation` train / val / test | 554 / 69 / 70 (+ add 578 / 72 / 73) | 1,133 / 141 / 142 |
| Bitext test with a same-intent train message ≥ 0.8 | 60.8% | 60.1% |
| Highest same-intent train–test similarity | 0.8998 | 0.8999 (< 0.9) |

Only per-intent counts and which rows land in which part moved, because the split is now stratified on 23 intents.

## Proof
- `tests/test_labels.py`: exactly 23 intents, `add_night` → `change`, and `change` is still in the list.
- `tests/test_prepare_bitext.py`: totals plus the new pinned per-intent counts for `change`. A rerun is byte-identical, and the committed files equal a fresh rebuild.
- Code review: reverting the label map makes 4 tests fail.
- Full suite: 91 passed.

## Reviews
Self-review (ml-decision-review), ml-judge and code-reviewer, all with verdicts "accept with caveats" or "with fixes". The full reviews and decisions are in `docs/reviews/m1.2-e1.md`.

| Finding | Outcome |
|---|---|
| Synthetic sizes assumed 24 intents | Fixed: 10 / 20 per intent (user chose A) |
| Class imbalance: `change` is 2nd largest (1,133 vs 405) | Accepted. Affects line: M2–M4 report macro-F1; M3 checks per-intent recall before any class weights |
| Claim that "near-copies now get removed" was wrong | Fixed: 0 extra rows, stated in the audit and the plan |
| Stale "24" in docs | Fixed |
| Per-intent counts not pinned | Fixed: new test |
| Shortcut words bed/child now belong to `change` | Noted in the audit |

🤖 Generated with [Claude Code](https://claude.com/claude-code)
