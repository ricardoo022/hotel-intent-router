# M1.2 B3: synthetic test set and probes

## What
- `data/processed/synthetic_test.csv`: 430 in-list + 100 off-list in 10 kinds, none used in validation (restaurant or spa booking, laundry, babysitting, medical help, minibar, borrow an item, tickets and tours, parcel or mail, car rental, special arrangement). 20 off-list messages are look-alikes that borrow one intent's wording, listed in the review file.
- `data/processed/synthetic_test_probes.csv`: 30 probes: 21 shortcut words from the X1 list used with another intent, plus 6 typo'd key words (B8).
- Set rows + probe rows = 20 per intent (10 intents have 18 in the set, 10 have 19, 3 have 20). Decided at the start of B3.
- `data/processed/synthetic_test_review.json`: blind check (2 runs), hand review of the 0.8–0.9 band, look-alike list; tied to the set by SHA-256.
- New test `test_committed_test_set_meets_b3_acceptance`. No `src/` or `scripts/` changes.

Claude (claude-opus-5-5) wrote the messages and labels against `docs/labelling-guide.md`. M4 scores the test set and the probes once; M2/M3 sessions must not open these files.

## Results (`results/data_report.json` → `synthetic`, PASSED)

| Check | Test set | Validation (for comparison) |
|---|---|---|
| Messages ≥ 0.9 similar to Bitext / within the set | 0 / 0 | 0 / 0 |
| Pairs ≥ 0.9 between any two of the 4 synthetic files | 0 | — |
| Closest Bitext row 0.8–0.9 | 10 (1.9%), all read; 5 rewritten earlier | 13 (4.6%) |
| Lengths | 2–42 words; 2.6% under 5; 5.5% over 30 | 1–36; 8.6%; 5.0% |
| Contain a number | 37.2% | 38.9% |
| Same-set nearest-neighbour similarity (Bitext at same size) | 0.41 (0.62–0.64) | 0.37 (0.57–0.59) |
| Blind label check (haiku, fresh context, guide only) | **152/154** over 2 runs, all 23 intents, probes 30/30, look-alikes 20/20 | 86/86 |

## Reviews
Self-review, ml-judge and code-reviewer (both sonnet, fresh context). Full text: `docs/reviews/m1.2-b3.md`; blind check: `docs/reviews/m1.2-b3-blind-check.md`.

| Finding | Outcome |
|---|---|
| Acceptance test missed agreement rate, intent coverage, probe rules | Fixed: asserts added |
| Off-list too prototypical, no look-alikes recorded | Fixed: 20 rewritten as look-alikes, blind check 40/40, listed and tested |
| Fewer short/casual messages than validation (2.6% vs 8.6% under 5 words; 11% vs 20% lowercase) | **Known limitation** (user's decision): test may score slightly higher than validation; M4 states it |
| Hand-review record listed no rows | Fixed: points to the band rows in the report |
| Checker's 10 boundary cases, same-family limit | Logged in the audit for M4 error analysis |
| "Valet available on arrival?" read as facilities by the checker | Label kept as `book_parking_space` (user's decision) |
| The blind checker is the same model family as the writer | **Known limitation** |
| The set is written by Claude | **Known limitation**: if the comparison LLM is Claude, say so in the post |

🤖 Generated with [Claude Code](https://claude.com/claude-code)
