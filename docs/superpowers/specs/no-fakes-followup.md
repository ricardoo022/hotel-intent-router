# No-fakes follow-up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the unused fake-sender hook from the writer and make the CI skip warning say truthfully which tests CI skips.

**Architecture:** Two independent edits. `writer.py` loses its `send` parameter, so `_paid_call` calls `_send` directly. `ci.yml` warning text names every skip reason.

**Tech Stack:** Python 3.12, pytest, GitHub Actions.

## Why and problem

The independent review of PRs #64-#69 found `call_writer` and `top_up_writer` still take `send=_send`, a hook for a fake sender; no caller passes it. It invites a fake back. CI also says skips are "raw Bitext is not downloaded", but Docker tests skip too (`tests/conftest.py:25`: no `models/`, no Docker) and the live LLM test (`tests/test_llm_backup.py:229`) skips unless `RUN_LIVE_LLM=1`.

## Not changing

- `_check_reply` and the key redaction in `_paid_call` (writer.py:138) have no test that fails when they break. A test needs real saved writer reply bytes; none exist and a paid call is not allowed. Listed under Not proven in the PR.
- `MAX_TRIES` retries in `scripts/07_llm_router.py:39` stay untested; listed under Not proven.
- No fakes are added to make skipped tests run.

## Proof

Before: `rg "send=_send|send," src/hotel_router/writer.py` finds the hook; CI warning says only "raw Bitext". After: no `send` parameter; the warning names Bitext, Docker with `models/`, and the paid run. No model or data claim: no control.

## File Structure

- Modify `src/hotel_router/writer.py`: `call_writer`, `top_up_writer`, `_paid_call` lose `send`.
- Modify `.github/workflows/ci.yml` (Tests step warning text).

### Task 1: Remove the send hook

**Files:**
- Modify: `src/hotel_router/writer.py` (`_paid_call`, `call_writer`, `top_up_writer`)
- Test: `tests/test_writer.py`

**Interfaces:**
- Produces: `call_writer(brief_path, key, out_dir, model=MODEL, today=None)` and `top_up_writer(brief_path, key, out_dir, intent, count, today=None)`; `_paid_call(message, key, out_dir, model, check)` calls `_send(URL, headers, data)`.

- [x] **Step 1: Write the failing test.** `test_writer_functions_take_no_send_hook`: `inspect.signature` of `call_writer`, `top_up_writer` has no `send` parameter.
- [x] **Step 2: Run it and see it fail.** Run: `uv run pytest -q tests/test_writer.py -k send_hook` Expected: FAIL.
- [x] **Step 3: Remove `send` from the three functions** and call `_send` directly in `_paid_call`.
- [x] **Step 4: Run it and see it pass.** Run: `uv run pytest -q tests/test_writer.py` Expected: PASS.

### Task 2: Truthful CI skip warning

**Files:**
- Modify: `.github/workflows/ci.yml` (Tests step comment and `::warning` text)

- [x] **Step 1: Rewrite the comment and warning** to say CI skips tests needing raw Bitext (`data/raw/`), tests needing the M4 checkpoint or `models/` (not in git, so the Docker service tests too), and the live paid LLM test.
- [x] **Step 2: Check.** Run: `uv run python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/ci.yml'))"` Expected: exit 0; `rg "raw Bitext is not" .github/workflows/ci.yml` finds nothing.

## Acceptance

- No `send` parameter in `writer.py`: `rg "send=" src/hotel_router/writer.py` prints nothing.
- Warning names every skip reason seen in CI (Bitext, models/ and checkpoint, Docker, live LLM): `rg "Docker" .github/workflows/ci.yml`.
- Full suite and ruff pass.

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 1 | Writer without the send hook, plus truthful CI skip warning | 40 |
