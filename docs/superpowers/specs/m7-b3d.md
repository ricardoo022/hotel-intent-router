# M7 B3d: the demo command and the replay check (PR 4 of 4)

> Written after the code, like `m7-b3.md`, because the new `.md` files waited on approval. The plan for all four PRs is in `m7-b3.md`.

> **Follow-up (2026-12-20):** `--fake-llm` and `FakeLlm` below were removed by the no-fakes follow-up in `docs/superpowers/specs/m7-b3.md` (Ricardo: never use fake LLMs). The demo's LLM modes use `--live-llm` (paid) or, without it, replay E1's real saved answer for one of the 280 validation messages and otherwise stop saying a live LLM is needed. The replay check is unchanged.

**Goal:** one command that sends a message through a chosen mode, or all three side by side, and prints where it ended, the path, the confidence, the LLM cost and the time. And a replay check that runs the saved answers through the app. No paid call: the LLM modes need `--fake-llm` (labelled FAKE) or an explicit `--live-llm` with a key.

**Architecture:** `scripts/20_route_message.py` is thin and builds a `Router`. `router_replay.py` holds `SavedModel` and `SavedLlm`, which answer from saved CSV files, and one `replay_*` function per mode. `scripts/21_replay_check.py` prints the counts.

## Why and problem

PRs 1 to 3 have no way to try the app by hand, and the B3 story wants it checked against saved answers. Example: `20_route_message.py "Can we check in at 10am tomorrow?" --mode all --fake-llm` must show three rows and say the LLM is fake. The criterion "280 of 280 against E1's saved answers" cannot be met: E1 and X1 files do not exist. The check says OPEN. It never says met.

## Not changing

- The graph, the clients and the prompt (PRs 1 to 3).
- `results/`, `data/`, the model and the service. The replay only reads val files (`results/distilbert_varied_predictions_val_scaled.csv`, `results/llm_predictions_val.csv`). It never opens a test file.
- No LLM call is made by any test or by the replay.

## Rules

- An LLM mode without `--fake-llm` or `--live-llm` is refused (exit 2). `--live-llm` without `OPENROUTER_API_KEY` is refused. The key is never printed.
- Fake runs print a FAKE banner. The hybrid cut-off prints as provisional. A cost that is `None` prints as "missing", not 0.
- Replay: model only must match the saved intents; LLM only and hybrid are replayed on the saved M3 answers (230 in-list messages); rows without a saved LLM answer are counted and not replayed.
- The replay always prints the E1 and X1 criterion as OPEN. Exit 0 means only that the M3 replay matches, not that B3 is done. Its hybrid numbers are replay only and are not a result: the cut-off is provisional, the answers come from the M3 prompt, and the 36 unsure off-list messages are not replayed.
- Fake runs mark the fake cost `(pretend)` on every row. `--fake-llm` and `--live-llm` cannot be used together.

## Proof

Tests run both scripts with a fake model service and `FakeLlm`, and replay tiny CSV files made in `tmp_path`. Two tests replay the real saved val files (skipped if missing). It did not work if any fails. Real check: the demo against the Docker model service, and the replay on the saved val files, both captured.

**Control:** none. No model or data claim: the replay compares the app with the saved answers it was built from.

## ML review (ml-decision-review)

B: only val files are read. K (reporting): the fake LLM and the provisional cut-off are labelled in the output; the replay says OPEN for E1 and X1. Verdict: Accept.

## Task 1: replay, demo and check

- [x] Test and build the replay module (`SavedModel`, `SavedLlm`, three `replay_*` functions).
- [x] Test and build the demo command.
- [x] Test and build the replay check script.

Prove: `uv run pytest -q tests/test_router_replay.py tests/test_route_message_cli.py tests/test_replay_check_cli.py`.

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 4 `m7-b3d` | The demo command, the replay module and the replay check script | 560 |
