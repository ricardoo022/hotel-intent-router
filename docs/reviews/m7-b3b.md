# Review: M7 B3 PR 2, the LLM client

Judge reviewed commit: ec43364682bc3f7eb6c19c2832bdb17baf92879b
Judge reviewed commit: e38659f7e00d504dbeeeb90f480f3b25997d2eaa

Verdict: **Accept** (after the fixes below).

## ml-decision-review (self-review)

No model is trained and no score is produced. A (leakage): the prompt writer saw only the labelling guide and the M3 prompt, no val or test message. B: no test file opened. F (LLM-written data): Claude wrote the prompt, as it wrote the M3 one; M7 E1 replaces it. Verdict: Accept, the prompt is provisional and not tuned.

## ml-judge (fresh context, commit ec43364)

All six decisions: Accept with caveats; none Revise.

| Finding | Outcome |
|---|---|
| The prompt lists the same off-list kinds as the guide that the test set was built from, so the "none of these" score may be optimistic | Accepted: said in the post, E1's writer must not see those kinds |
| "Not tuned" rests on the writer's word, no raw reply is saved | Accepted: the provenance file says "single draft" |
| The prompt is new, so M3's 230 of 230, cost and latency do not transfer to it | Accepted: PR 4 labels the replay as the M3 prompt |
| Client defaults are 3 tries and 30 s, M3 used 5 and 60 s | Accepted: a deliberate choice, named here |
| A negative cost was summed as real | Fixed: counts as missing, test |
| A limit equal to the retries ends as `failed`, not `limit` | Fixed: test pins it |
| `FakeLlm` cost could reach a results table | Accepted: PR 3 puts `is_fake` in the record, PR 4 labels it |
| Captured real-transport run missing from the diff | Fixed: `capture.sh` run, in the PR's Evidence |

## code-reviewer (Opus, fresh context, commit ec43364)

Verdict: merge with small fixes. No critical problem.

| Finding | Outcome |
|---|---|
| No test pins the `Authorization` header (sending no key passed) | Fixed: assertion, shown to fail when the header is broken |
| The call-limit test ignores the waits (a wait before a refused try passed) | Fixed: `sleeps == [2]` |
| Negative cost accepted | Fixed (same as above) |
| `except Exception` turns our own bugs into `failed` without a log | Accepted: reception is the safe end, the detail keeps the error type |
| `configs/` and `scripts/` must ship with the app | Accepted: PR 4 runs from the checkout; a Docker image is not part of B3 |
| `FakeLlm` accepts any answer string | Accepted: tests for `invalid` use the real client |

## Fix check (code-reviewer, fresh context, commits ec43364 to e38659f)

All four fixes confirmed; each new assertion fails when its line is broken (3 breaks seen directly, 1 not confirmed to hit the new test). No new defect.
