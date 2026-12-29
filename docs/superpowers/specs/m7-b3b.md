# M7 B3b: the LLM client and the "none of these" prompt (PR 2 of 4)

> Written after the code, like `m7-b3.md`, because the new `.md` files waited on approval. The plan for all four PRs is in `m7-b3.md`.

> **Follow-up (2026-12-20):** `FakeLlm` and the scripted transports named below were removed by the no-fakes follow-up in `docs/superpowers/specs/m7-b3.md` (Ricardo: never use fake LLMs). The client now runs against real saved validation answers, the real Docker service or real closed-port failures; untested behaviours need a paid call.

**Goal:** a client that asks `google/gemini-3.8-flash` on OpenRouter for one guest message's intent, with the "none of these" answer, retries, a call limit and exact cost counting. No paid call is made in this work: tests use a fake transport.

**Architecture:** `OpenRouterLlm.ask(text, tries_allowed)` returns an `LlmOutcome`. It reuses the transport of `scripts/07_llm_router.py` (loaded from the file, so there is one copy). `FakeLlm` has the same interface for tests and demos.

## Why and problem

PR 3 needs an LLM step in the graph. The M3 script labels a file in bulk, cannot answer "none of these", does not count tries, and loses the cost of a failed try. Example: a 503 then a good answer must report 2 tries and say that one try had no reported cost.

## Not changing

- `scripts/07_llm_router.py` and the M3 results: the client loads the script, it does not edit it.
- The graph: PR 3 uses the client.
- The prompt text after the writer wrote it. It is provisional until M7 E1; it is not tuned.

## Proof

Tests with a scripted transport: request body (model, temperature 0, the prompt from the file, an enum of the 23 intents plus `none_of_these`); a 503 and a 429 are retried with waits 2 and 4; a 401 is not retried; an answer outside the list is `invalid` and not retried; a cost that is missing, not a number, NaN or a boolean counts as missing, not zero; the call limit stops retries inside one message; zero tries allowed makes no call; the API key never appears in the outcome, the repr or the detail. It did not work if any fails. Real transport check: a captured run builds the request with a fake opener and prints its body keys and the prompt's SHA-256 against `configs/llm_prompt_none_v1.provenance.json`. No live call.

**Control:** none. No model or data claim.

## ML review (ml-decision-review)

A leakage: the prompt writer saw only `docs/labelling-guide.md` and the M3 prompt (record in the provenance file); no val or test message. B test set: not opened. F LLM-written data: the prompt is written by Claude, as the M3 one was; M7 E1 replaces it. Verdict: Accept; the prompt is provisional.

## Task 1: the prompt, the client and the fake

- [x] Test and build `load_prompt` and the prompt file check (hash equals the provenance record).
- [x] Test and build `OpenRouterLlm` and `LlmOutcome` (statuses `ok`, `invalid`, `failed`, `limit`).
- [x] Test and build `FakeLlm`.

Prove: `uv run pytest -q tests/test_router_actions.py tests/test_router_clients.py`, then the captured prompt and request check.

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 2 `m7-b3b` | The LLM client: OpenRouter transport, retries, call limit, cost counting, fake LLM, the versioned prompt | 380 |
