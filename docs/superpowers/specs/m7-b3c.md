# M7 B3c: LLM-only and hybrid modes (PR 3 of 4)

> Written after the code, like `m7-b3.md`, because the new `.md` files waited on approval. The plan for all four PRs is in `m7-b3.md`.

> **Follow-up (2026-12-20):** `FakeLlm` below was removed by the no-fakes follow-up in `docs/superpowers/specs/m7-b3.md` (Ricardo: never use fake LLMs). The graph tests use real saved validation answers, the real Docker service and real closed-port failures; untested behaviours need a paid call.

**Goal:** the router app gets two more modes, `llm_only` and `hybrid`, built on the PR 2 client. The cut-off is a setting. 0.90 is a provisional default, because M7 X1 has not run. No paid call is made: tests use `FakeLlm`.

**Architecture:** one LangGraph `StateGraph`; `RouterSettings.mode` picks the route. Nodes: `ask_model`, `check_input`, `ask_llm`, `act`, `reception`. `Router(settings, model_client, llm_client, clock)`.

## Why and problem

PR 1 only routes with the model. The story needs the LLM alone and the model with the LLM as backup, with the same result record. Example: in hybrid, "my tv remote is broken" gets confidence 0.34 from the model, so it must go to the LLM. A message the service refuses with a 400 must not cost an LLM call.

## Not changing

- The model-only path and its tests keep passing unchanged. `threshold` still applies to model only.
- `scripts/07_llm_router.py`, the service, `results/`, `data/`.
- The cut-off value: 0.90 is provisional. X1 sets the real one; the app only reads the setting.

## Rules

- Hybrid: confidence `>=` cut-off keeps the model's action. Below it goes to the LLM.
- Hybrid, service 400: reception (`invalid_input`), no LLM call. Service down: the app's own check of the message runs, then the LLM.
- LLM only: the app's own check (empty or over 10,000 characters is reception), then the LLM. Service never called.
- LLM `none_of_these` is reception (`llm_none_of_these`); `invalid` is `llm_invalid_answer`; `failed` is `llm_failed`; `limit` is `llm_call_limit`.
- `cutoff` must be 0 to 1 and `max_llm_tries` 0 or more, or the settings are refused. An LLM answer outside the 23 intents goes to reception as `llm_invalid_answer`.
- `threshold` applies to model only and is not kept in the other records.
- Known limits: if a client raises after paid tries, the record shows 0 tries; a partly reported cost is a sum, so read `llm_tries_without_cost` with it; the call counter belongs to one `Router`, so use one `Router` per setup.
- `max_llm_tries` is the call limit across the run's messages. The client is told how many tries are left; with none left it is not asked.
- The record adds `llm_status`, `llm_answer`, `llm_tries`, `llm_cost_usd` (`None` when every try lacked a cost), `llm_tries_without_cost`, `cutoff`, `prompt_version`.

## Proof

Tests with `FakeLlm` and a fake model client cover each rule above, the cut-off at the value and just below it, each cell of the failure table, retries adding up in the record, and an unexpected client error never crashing a message. It did not work if any fails. Real check: the PR 4 demo runs all three modes against the Docker service with the fake LLM, labelled as fake.

**Control:** none. No model or data claim; the cut-off is not chosen here.

## ML review (ml-decision-review)

H threshold: 0.90 is a placeholder, not a decision. The code names it `PROVISIONAL_CUTOFF`, the record holds the value used, and the PR 4 demo prints it as provisional. X1 must set the real value before any X2 run. B test set: not opened. Verdict: Accept.

## Task 1: the two modes

- [x] Test and build `llm_only` (check, ask, act or reception).
- [x] Test and build `hybrid` (cut-off, hand-over, 400 versus service down).
- [x] Test and build the record fields and the call limit.

Prove: `uv run pytest -q tests/test_router_graph.py`.

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 3 `m7-b3c` | `llm_only` and `hybrid` modes, cut-off setting, call limit, full record | 450 |
