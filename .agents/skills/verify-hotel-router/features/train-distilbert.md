# Train DistilBERT

Train DistilBERT fine-tunes DistilBERT on Bitext train with the schedule in `configs/distilbert_b1.json`, keeps the model after the last epoch, scores it on the validation sets, prints the scores next to the baseline's, and writes `distilbert_metrics.json`, `distilbert_predictions_val.csv` and the model folder.

## Sub-features

- `distilbert-run` the script exits 0, prints one line per epoch, the summary lines, the McNemar line, the recall table and `training healthy`.
- `distilbert-agreement` a second run predicts the same intent on at least 99% of rows.
- `distilbert-rescore` a plain pandas + sklearn re-score of the written predictions matches the printed summary and the written metrics.
- `distilbert-unhealthy` a diverging run exits non-zero.
- `distilbert-no-test` the run reads only train, val and probe files and the baseline's validation predictions, never a `*_test*` file.

## How to get to it (user POV)

- Run `uv run python scripts/05_train_distilbert.py` from the repo root. Flags: `--config` (default `configs/distilbert_b1.json`), `--processed-dir`, `--baseline-dir`, `--out-dir` (default `results`), `--model-dir` (default `models/distilbert_seed42`), `--device mps|cpu` (default: mps if available).

## Driving it with capture.sh

Preconditions:

- `uv sync` has exited 0. Raw data is not needed.
- The weights named in the config (model and revision) are in the Hugging Face cache, or the machine may download them (about 270 MB).
- Training runs on the Mac GPU (MPS). Each run takes several minutes.

- **Run.** Run `.agents/skills/verify-hotel-router/scripts/capture.sh "$EVID" train-distilbert -- uv run python scripts/05_train_distilbert.py --out-dir "$WORK/run" --model-dir "$WORK/run/model"`. Exit `0`; the last line is `training healthy`.
- **Re-score.** Run `.agents/skills/verify-hotel-router/scripts/capture.sh "$EVID" distilbert-rescore -- uv run python .agents/skills/verify-hotel-router/scripts/rescore.py "$WORK/run" "$EVID/train-distilbert.out" "$WORK/run/distilbert_metrics.json" distilbert`. It prints `re-score OK`.
- **Agreement.** Run the training again into `"$WORK/rerun"`, then compare `predicted` row by row, matched on `(set, text)`, between the two `distilbert_predictions_val.csv` files. At least 99% must match. Do not use `cmp`: MPS runs are not byte-identical.
- **Break it on purpose.** Copy the config to `"$VERIFY_ROOT"`, set `"learning_rate": 0.2`, and run with `--config` pointing at the copy and outputs under `"$WORK/red"`, as step `train-distilbert-red`. The run must exit non-zero. The green run is the red command without `--config`.

## Gotchas

- The default `--out-dir` and `--model-dir` overwrite the committed `results/distilbert_*` and the saved model. Pass both unless the change is meant to regenerate them.
- An unhealthy run still writes its files before it exits 1. Check the exit code before committing outputs.
- A rerun moves the loss and AUROC in the third or fourth decimal. Judge reruns on the predicted intents.
- Expected scores are in `results/distilbert_metrics.json`.
