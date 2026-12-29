# Train baseline

Train baseline fits the M2 baseline (TF-IDF words + logistic regression, fitted on Bitext train only), scores it on the validation sets, prints four summary lines, and writes `baseline_metrics.json` and `baseline_predictions_val.csv`.

## Sub-features

- `baseline-run` the script exits 0 and prints the Bitext val, synthetic val, off-list AUROC and probes lines.
- `baseline-repro` both written files are byte-identical to the committed ones in `results/`.
- `baseline-rescore` a plain pandas + sklearn re-score of the written predictions matches the printed summary and the committed `results/baseline_metrics.json`.
- `baseline-no-test` the run reads only train, val and probe files, never a `*_test*` file.

## How to get to it (user POV)

- Run `uv run python scripts/04_train_baseline.py` from the repo root. Flags: `--processed-dir` (default `data/processed`), `--out-dir` (default `results`).

## Driving it with capture.sh

Preconditions:

- `uv sync` has exited 0. Raw data is not needed: this step reads only `data/processed/`. (The doctor's raw-data lines fail on a fresh worktree; that does not block this recipe.)
- `$WORK/out` exists (`mkdir -p "$WORK/out"`).

- **Run.** Run `.agents/skills/verify-hotel-router/scripts/capture.sh "$EVID" train-baseline -- uv run python scripts/04_train_baseline.py --out-dir "$WORK/out"`. Exit `0` in about 30 s. Stdout has two `wrote .../baseline_*` lines, then `bitext_val: accuracy 0.9869, macro-F1 0.9885`, `synthetic_val: accuracy 0.4, macro-F1 0.4023`, `synthetic_val off-list AUROC: 0.5399`, `probes: 7 right, 11 wrong of 18`.
- **Byte-identical.** Run `for f in baseline_metrics.json baseline_predictions_val.csv; do cmp "$WORK/out/$f" results/$f && echo "$f identical"; done | tee "$EVID/train-baseline.cmp"`. Two `identical` lines.
- **Re-score.** Run `uv run python .agents/skills/verify-hotel-router/scripts/rescore.py "$WORK/out" "$EVID/train-baseline.out" results/baseline_metrics.json | tee "$EVID/train-baseline.rescore"`. It recomputes accuracy, macro-F1, off-list AUROC and probes from `baseline_predictions_val.csv` (no `hotel_router` import) and prints `re-score OK`; any mismatch prints `::error::` lines and exits 1. This catches a bug in the metric code that was committed together with regenerated `results/`, which `cmp` cannot see. It does not re-fit the model, so a training or prediction bug committed with regenerated results is out of its reach. CI runs it after the `cmp` step.
- **Break it on purpose.** In `src/hotel_router/baseline.py` change `"C": 1.0` to `"C": 0.001`, re-run as `train-baseline-red` (expect `bitext_val: accuracy 0.1077`, `probes: 2 right, 16 wrong of 18`, both files differ from `results/`, exit still 0), `git checkout -- src/hotel_router/baseline.py`, re-run as `train-baseline-green` (back to the numbers above, both `identical`).
- **Before vs after.** For a change meant to alter the numbers, repeat the run on `main` in its own `RUN_ID` and paste both four-line summaries side by side.

## Gotchas

- Always pass `--out-dir "$WORK/out"`; the default overwrites the committed `results/baseline_*`.
- Expected numbers are from commit `8615ac8`. A change that moves them must show the new values next to a run on `main`.
- The metrics file may hold per-class detail from validation sets only. Never open `synthetic_test*.csv` to cross-check.
