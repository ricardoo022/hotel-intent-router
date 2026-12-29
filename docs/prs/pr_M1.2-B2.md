# M1.2 B2: synthetic validation set

## What
- `data/processed/synthetic_val.csv`: 230 in-list (10 per each of the 23 intents) + 50 off-list in 7 kinds.
- `data/processed/synthetic_val_probes.csv`: 18 shortcut probes.
- `data/processed/synthetic_val_review.json`: the blind-check and hand-review record.

Claude (claude-opus-5-5) wrote the messages and labels against `docs/labelling-guide.md`. M4 uses this set to choose the confidence threshold and to calibrate; M3 uses it for scoring.

Code changes:
- Each file has a notes column: `off_list_kind` on off-list rows, `shortcut` on probes. Models read only `text` and `intent`.
- A hand-written review record is validated (keys, counts, every disagreement names a real line) and tied to the set by its SHA-256, so a rewritten set makes its old review fail as stale. The check copies it into `data_report.json`.
- The script rejects a review that has no matching set, and warns when a set has no review.
- Plan: R1 is removed, since each item has its own review.

## Results (`results/data_report.json` → `synthetic`, PASSED)

| Check | Result |
|---|---|
| Messages ≥ 0.9 similar to Bitext / within the set / set vs probes | 0 / 0 / 0 |
| Closest Bitext row 0.8–0.9 | 13 (4.6%), all read by hand; 3 rewritten earlier because they read like Bitext. Bitext test vs its own train: 60.1% |
| Lengths | 1–36 words; 8.6% under 5 words; 5.0% over 30 words |
| Contain a number | 38.9% |
| Openings used more than twice | none |
| Same-set nearest-neighbour similarity | 0.371, vs deduplicated Bitext train 0.568–0.595 (more varied) |
| Off-list kinds | 7 (restaurant/spa booking kept for the test set) |
| Blind label check (haiku, fresh context, guide only) | **86/86**: covers all 23 intents and every message rewritten after review |

## Proof
- `tests/test_synthetic.py::test_committed_validation_set_meets_b2_acceptance` checks the committed files against the B2 acceptance criteria: counts, 10 per intent, ≥ 6 kinds, probe count, variety rules, review present and current, report passed.
- Unit tests cover the notes column, review validation and staleness, the orphan-review error and note stripping.
- The code reviewer broke 4 code paths on purpose and each was caught.
- Full suite: 107 passed.

## Reviews
Self-review, ml-judge and code-reviewer. Full text and decisions: `docs/reviews/m1.2-b2.md`. Blind-check runs: `docs/reviews/m1.2-b2-blind-check.md`.

| Finding | Outcome |
|---|---|
| Intent words give labels away (e.g. "customer service" in most `customer_service` lines) | Fixed: reworded |
| 3 probes contained their own intent word | Fixed: replaced with real shortcut tests (someone → `store_luggage`, understand → `check_menu`, clean → `check_hotel_facilities`) |
| 2 unclear labels, 2 off-list rows that read as info questions | Fixed: rewritten |
| Long messages only 1% | Fixed: 5% |
| Off-list had no look-alikes | Partly fixed: 7 look-alikes added |
| Blind sample missed 5 intents, including the merged `change` | Fixed: new run covers all 23 intents |
| Review record not tied to the data; missing tests on committed files | Fixed: SHA-256 tie, validation, integration test |
| The blind checker is the same model family as the writer | **Known limitation**: 100% agreement can hide shared misreadings |
| The set is written by Claude, so it may be easier than real guests | **Known limitation**: the post says "synthetic hotel messages" |

Decisions taken during B2:
- E1 (PR #5): merge to 23 intents.
- Quota of 10 per intent.
- The 10 `change` messages kept (`docs/reviews/m1.2-b2-change-picks.md`).
- The EV-charger message rewritten.
- The review fix pack, logged in `docs/data-audit.md` with an Affects line for B3 and M4.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
