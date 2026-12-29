# Review: M7 B3 PR 3, LLM-only and hybrid modes

Judge reviewed commit: 8dbcaae7dc47d5b3c820cf1f03fe8ea22b1f8719
Judge reviewed commit: c76affdee83214bc0ea2d4ff30c80d037ce79295

Verdict: **Accept** (after the fixes below).

## ml-decision-review (self-review)

No training and no scoring. H (threshold): 0.90 is a placeholder from the plan, not chosen here; X1 sets the real value. B: no test file opened, nothing tuned. K (reporting): the demo in PR 4 must label the fake LLM and the provisional cut-off. Verdict: Accept.

## ml-judge (fresh context, commit 8dbcaae)

All five decisions: Accept with caveats; none Revise.

| Finding | Outcome |
|---|---|
| Spec said the record labels the cut-off provisional, it does not | Fixed: spec now says the code names it `PROVISIONAL_CUTOFF`, the record holds the value, the PR 4 demo prints the label |
| `cutoff` has no range check (NaN sends everything to the LLM) | Fixed: refused outside 0 to 1, 3 tests |
| The default 0.90 can reach X2 without X1's value | Accepted: X1 must set it before any X2 run (spec says so); PR 4 demo prints it as provisional |
| 280 of 280 agreement with E1 and X1 not proven here | Accepted: E1 and X1 have not run; PR 4 builds the replay check and reports the criterion OPEN |
| A below-cut-off intent is dropped when the LLM fails | Accepted: the spec asks for reception; X2 reports it |
| `except Exception` around the model call reads a client bug as "service down" | Accepted: pinned by the no-crash test; hybrid then asks the LLM, which is the safe end |
| The try counter belongs to one `Router`, is not thread-safe | Accepted: written in the spec's known limits |
| A partly reported cost is a plain sum; a client that raises after paid tries shows 0 tries | Accepted: written in the spec's known limits; X2 reads `llm_tries_without_cost` with the cost |

## code-reviewer (Opus, fresh context, commit 8dbcaae)

Verdict: merge with fixes. No critical problem; 5 of 6 lines broken on purpose were caught.

| Finding | Outcome |
|---|---|
| `cutoff` and `max_llm_tries` never checked | Fixed (same as above); a negative or boolean try limit is refused, 2 tests |
| No test pins the default 0.90 (changing it to 0.5 passed) | Fixed: test of the default and the record, seen to fail on 0.5 |
| An LLM answer outside the 23 intents raised `KeyError` | Fixed: reception as `llm_invalid_answer`, test |
| A client that raises is recorded with 0 tries | Accepted: spec's known limits |
| `threshold` is not kept in the hybrid or LLM-only record | Accepted: spec says it applies to model only |
| Spec written after the code | Accepted: stated in the spec |

## Fix check (code-reviewer, fresh context, commits 8dbcaae to c76affd)

All four fixes confirmed; each new test fails when its guarded line is broken. New minor points, accepted: `max_llm_tries` allows a float such as 2.5; `cutoff` is `None` in non-hybrid records, which no test pins.
