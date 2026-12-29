# Review: no-fakes follow-up (remove send hook, truthful CI skip warning)

Judge reviewed commit: d57fba6a61cb89490ef1c32e44f532e00f510f93

No ML decision, data, threshold or claim changes (ml-decision-review: nothing in A-K applies).

## ml-judge (fresh context): Accept with caveats
- `send` is gone from `call_writer`, `top_up_writer`, `_paid_call`; no caller passes it.
- Caveat: the test checks the two public signatures only; `_paid_call` could grow a hook again. Accepted: the public API is what invites a fake.
- Caveat: the CI warning is one fixed string printed for any skip, so it can name causes it did not check (also skips: saved files missing, no system python3). Accepted: `-rs` in the log stays the exact list.

## code-reviewer: Accept with caveats
- `test_writer_functions_take_no_send_hook` bites: with `send=_send` put back in `call_writer` in a throwaway worktree it failed (1 failed, 26 passed).
- `ci.yml` parses; every named skip reason exists in the tests.
- Minor: the comment says "four kinds" but lists three reasons plus the paid-run skips; accepted, the warning text is accurate.
- Frozen spec `m3-b2.md` still shows `send=_send`: left, it is history.
- Two commits share one message (`1fe2523`, `d57fba6`): the second ticks the spec; not rewritten.

## Not fixed on purpose
- `_check_reply` and the key redaction in `_paid_call` stay untested: needs real saved writer reply bytes, none exist, a paid call is not allowed.
- `MAX_TRIES` retries in `scripts/07_llm_router.py` stay untested.
