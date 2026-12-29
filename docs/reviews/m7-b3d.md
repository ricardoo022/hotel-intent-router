# Review: M7 B3 PR 4, the demo command and the replay check

Judge reviewed commit: e2769d8717517143c558990f10e17688c0102f88
Judge reviewed commit: 2a674fd7b242343a0c77074c45b37c4ff33d23af

Verdict: **Accept** (after the fixes below). The B3 criterion "280 of 280 on E1's answers and X1's table" stays OPEN.

## ml-decision-review (self-review)

No training and no choice of a cut-off. B: the replay reads only the two val files. K (reporting): fake costs and the provisional cut-off are labelled, and the replay says OPEN for E1 and X1. Verdict: Accept.

## ml-judge (fresh context, commit e2769d8)

Replay check, printed numbers, demo labelling: Accept with caveats. Key handling and paid-call refusal: Accept. No Revise.

| Finding | Outcome |
|---|---|
| "74 sent to the LLM" looks like hybrid accuracy but is in-list only, with a provisional cut-off and the M3 prompt | Fixed: prints "74 of 230 in-list sent to the LLM (replay only, not a result)" |
| The OPEN line says 280 next to 230 and 244 | Fixed: the line names the denominators and says they are the M3 prompt only |
| Fake cost shows as real on each row | Fixed: "(pretend)" on every fake row |
| `--fake-llm` with `--live-llm` silently used the fake | Fixed: refused, test |
| "The skipped rows are off-list" was text, not a check | Fixed: `skipped_in_list` is counted and printed, tests |
| Live banner hardcoded the model name | Fixed: the banner uses the client's own name, test |
| The hybrid "same" count rebuilds the rule inside the replay, so a copied bug would pass | Accepted: X1's table is the independent source and does not exist yet; the OPEN line says so |
| Confidences come from the saved scaled file, not the ONNX service | Accepted: parity with M5 was shown there (280/280 same intents); not re-proven here |
| Val numbers at 0.90 are in-sample for the cut-off | Accepted: never shown as a test result |

## code-reviewer (Opus, fresh context, commit e2769d8)

Verdict: merge with fixes. No critical problem; 6 breaks on purpose were all caught.

| Finding | Outcome |
|---|---|
| Exit 0 while E1 and X1 are OPEN | Accepted with text: the OPEN line and the spec say exit 0 only means the M3 replay matches |
| "74 sent" counts in-list only | Fixed (same as above) |
| Both flags together silently use the fake | Fixed (same as above) |
| `--fake-llm` takes an optional value, so a message after it is read as the answer | Accepted: the message is the first argument in every example |
| `SavedLlm` blank cost and empty answer untested | Fixed: test |
| LLM-only replay checks the saved answers against themselves | Accepted: a wiring check, not evidence about the LLM |
| Real-file tests skip if `results/` is missing | Accepted: the files are in git |

## Fix check (code-reviewer, fresh context, commits e2769d8 to e04ff83, then the banner test)

Six of seven fixes confirmed with the guarded line broken. The seventh (banner uses the client's name) had no test; one was added and fails when the name is hardcoded. The size limit (605 over 600 code lines) was fixed by a docstring-only commit (593); a fresh check confirmed no behaviour change.

---

Note (2026-12-20): `--fake-llm` and `FakeLlm` recorded in this review were removed by the no-fakes follow-up in `docs/reviews/m7-b3.md` and `docs/superpowers/specs/m7-b3.md`. The demo now replays E1's real saved answer for one of the 280 validation messages without `--live-llm`, or stops and asks for a live LLM; tests use real saved answers, the real Docker service and real closed-port failures.
