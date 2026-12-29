# Hotel Intent Router: fine-tuned BERT

Fine-tune a small BERT (DistilBERT, ~66M params) to route hotel guest messages to the right action, and run it fast on CPU via ONNX.

The question: can a small fine-tuned model match an LLM at routing guest messages, at a fraction of the cost and latency, without sending data out?

**The answer so far: it is much faster and has no per-call fee, but it does not match the LLM on accuracy.** Trained model: [Ricardo21312/hotel-intent-router](https://huggingface.co/Ricardo21312/hotel-intent-router) on Hugging Face.

## Results

Main test: 430 synthetic guest messages, one of 23 intents each. Intervals are 95% bootstrap intervals.

| Router | Macro-F1 | Accuracy | Median time per message | API cost per 1,000 |
|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.517 (0.463–0.554) | 52.1% | not measured | none |
| **DistilBERT (this model)** | **0.773** (0.731–0.808) | 77.7% | 4.9 ms (Apple M4 CPU, ONNX, 1 thread) | none |
| LLM (`google/gemini-3.8-flash`) | 0.993 (0.984–1.000) | 99.3% | 2.4 s (API call, network included) | $1.10 |

Read these numbers with four limits in mind:

- **Claude wrote the test messages and their labels.** There are no real guest messages in this test.
- **All three routers were helped by the guide behind the test.** The LLM's prompt holds the guide's intent definitions. Part of the training data for DistilBERT and the baseline was written from the same guide.
- **Off-list requests are a weak spot.** Of 100 messages that fit none of the 23 intents, the confidence threshold caught 27 (16 to 27 across five training seeds, mean 21). It also sent 9.8% of the valid messages to reception.
- **Bitext scores look far better than they should:** 99.8% accuracy on Bitext's own test split, where the baseline also gets 98.1%.

Sources: `results/m4_metrics.json`, `results/m5_latency.json`, `results/m4_llm_test_meta.json`.

**Scope of this repo: the small model, plus the LLM router (one prompt) and an app that combines them (M7).** It also records the LLM's cost and latency per call; the rest of the comparison is done separately. This repo produces the trained model, its metrics, and per-message predictions with confidence scores that the comparison can reuse. The LLM router is `scripts/07_llm_router.py` (M3 E1); its results on synthetic val are in `results/llm_val_meta.json`.

Full brief: [docs/plan.md](docs/plan.md)

## Data

| Set | Source | Size | Role |
|---|---|---|---|
| Bitext Hospitality | [Hugging Face](https://huggingface.co/datasets/bitext/Bitext-hospitality-llm-chatbot-training-dataset) (CDLA-Sharing 1.0) | 25,000 rows, 25 intents × 1,000 | train + easy test |
| Synthetic (ours) | Written by Claude, a sample of labels checked blind by a second Claude model | ~280 val + ~560 test | realistic validation + main test |
| NLU++ Hotels | [PolyAI GitHub](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0) | 997 unique | analysed only, not used |

Training uses Bitext relabelled to 23 intents (`search_hotel` merged into `book_hotel`, `add_night` merged into `change_hotel_reservation`) with near-copies removed. Messages outside the 23 are caught by a confidence threshold. Why: [docs/data-audit.md](docs/data-audit.md); intent definitions: [docs/labelling-guide.md](docs/labelling-guide.md).

## Project structure

```
docs/              project plan, data audit, labelling guide, design specs
notebooks/         data analysis behind the M1 decisions
configs/           training settings (model, epochs, learning rate, seed)
src/hotel_router/  shared code: labels, data loading, model, metrics
scripts/           one numbered script per step, run in order (download → train → evaluate → export)
data/raw/          downloaded datasets, untouched (not in git)
data/processed/    train/val/test splits ready for training (in git)
models/            trained checkpoints and ONNX export (not in git)
results/           metrics, predictions with confidences, charts (in git)
                   (`distilbert_predictions_val_rerun.csv` is evidence only, never a model's predictions)
tests/             sanity checks, mainly on the label mapping
```

## Setup

```bash
uv sync
uv run python scripts/01_download_data.py
```

## LLM router

The first command is paid: 230 LLM calls (needs `OPENROUTER_API_KEY`). It refuses to run while `results/llm_predictions_val.csv` exists. The second recomputes the LLM metrics with no calls.

```bash
uv run --env-file .env python scripts/07_llm_router.py
uv run python scripts/07_llm_router.py --score-only
```

## Routing service

Needs Docker and the exported model in `models/`, which is not in git. Download it from Hugging Face (about 540 MB):

```bash
uvx --from huggingface_hub hf download Ricardo21312/hotel-intent-router --exclude "onnx/*" --local-dir models/distilbert_varied_seed42
uvx --from huggingface_hub hf download Ricardo21312/hotel-intent-router --include "onnx/*" --local-dir models
```

Keep the `127.0.0.1:` prefix: without it, the whole network can reach the service.

```bash
docker build -t hotel-router-service:latest .
docker run -d --name hotel-router -p 127.0.0.1:8000:8000 -v "$(pwd)/models:/app/models:ro" hotel-router-service:latest
curl http://127.0.0.1:8000/health    # {"status":"ready"} once the model has loaded
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"message": "I want to book a room"}'
docker rm -f hotel-router
```

`uv run python scripts/verify_m5_b2.py` checks that the service gives the same intents as the model run directly, on the 280 synthetic validation messages.

## Router app

One LangGraph app that routes a message in three ways: the small model only, the LLM only, or the model first and the LLM when the model is unsure (hybrid). `--live-llm` makes paid LLM calls (two for all modes, more if a call fails and is retried) and needs `OPENROUTER_API_KEY`. Without `--live-llm`, an LLM mode replays E1's real saved answer when the message is one of the 280 validation messages; any other message stops and says a live LLM is needed. There is no fake LLM. The second command replays saved validation answers with no LLM call.

```bash
uv run --env-file .env python scripts/20_route_message.py "my tv remote is broken" --mode all --live-llm
uv run python scripts/21_replay_check.py
```

X1 froze the hybrid's cut-off at 0.90 on validation, and Ricardo kept the LLM prompt.

## Roadmap

PR numbers here and in `docs/` refer to the private development repo, so they have no links.

Goals and "done when" checks: [docs/plan.md](docs/plan.md#5-milestones) · Step-by-step plans: [docs/superpowers/plans/milestones.md](docs/superpowers/plans/milestones.md)

- [x] M0: Download data
- [x] M1: Data ready
  - [x] Audit: problems + proposed solutions ([docs/data-audit.md](docs/data-audit.md))
  - [x] Agree solutions; design in [docs/superpowers/specs/2026-11-20-m1-data-design.md](docs/superpowers/specs/2026-11-20-m1-data-design.md)
  - [x] Clean + split Bitext (23 intents, near-copies removed): 25,000 → 16,805 rows; train / val / test 13,444 / 1,680 / 1,681 (`scripts/02_prepare_bitext.py`)
    - [x] E1 project testable · B1 intents (24, then 23 after M1.2 E1) · B2 near-copy similarity
    - [x] Review of M1.1, findings proven in notebook 05
    - [x] B3 clean and split · B4 script, report, docs
  - [x] Generate synthetic val + test, review labels
    - [x] X1 similarity check design · B1 check script · E1 merge to 23 intents · B2 validation set (230 + 50 off-list, 18 probes) · B3 test set (430 + 100 off-list, 30 probes; PR #7)
  - [x] Tests + data report
- [x] M2: TF-IDF + logistic regression baseline
- [ ] M3: DistilBERT fine-tuned, beats baseline on synthetic val (met; one optional experiment, X2, is open)
  - [x] B1 Bitext-only run, seed 42: macro-F1 0.527 vs baseline 0.402 (PR #26)
- [ ] M4: Calibrated + evaluated once on Bitext + synthetic test; predictions exported (scored; the written report is open)
- [x] M5: Deploy: ONNX model served from Docker (PR #50, PR #52)
- [ ] M7: LangGraph router with an LLM backup (M6 was dropped)
  - [x] B3 the app with three modes (PRs #55 to #58); its replay on E1's and X1's results is closed (PR #62)

## Licence

- **Code and model weights:** [Apache 2.0](LICENSE).
- **Data** (`data/`, and the files in `results/` that contain message text): [CDLA-Sharing 1.0](LICENSE-DATA.txt), the licence of the Bitext dataset it builds on. [NOTICE](NOTICE) lists what was changed.
