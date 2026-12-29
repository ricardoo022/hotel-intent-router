---
name: verify-hotel-router
description: Drive the hotel-intent-router data pipeline (the numbered CLI scripts in scripts/) the way a user runs it, and capture proof that a change works. Use when a change touches scripts/, src/hotel_router/, data/processed/ or results/data_report.json, before claiming it works or opening a PR, or when asked to run, demo or verify the pipeline.
---

# Verify hotel-router

The user surface of this repo is a CLI pipeline: one numbered script per step, run in order with `uv run python scripts/NN_*.py`. Each step reads files and writes files; there is no server, UI or model yet. Proving a change means running the script, then checking the files it wrote and the lines it printed.

| Step | Script | Reads | Writes |
| --- | --- | --- | --- |
| Download | `scripts/01_download_data.py` | network (Hugging Face, GitHub) | `data/raw/` (gitignored) |
| Prepare Bitext | `scripts/02_prepare_bitext.py` | `data/raw/bitext/bitext_hospitality.csv` | `bitext_{train,val,test}.csv` + report section `bitext` |
| Check synthetic | `scripts/03_check_synthetic.py` | raw Bitext, `bitext_train.csv`, `synthetic_*.csv`, `*_review.json` | report section `synthetic` |
| Train baseline | `scripts/04_train_baseline.py` | `bitext_{train,val}.csv`, `synthetic_val*.csv` | `baseline_metrics.json`, `baseline_predictions_val.csv` |
| Train DistilBERT | `scripts/05_train_distilbert.py` | `configs/distilbert_b1.json`, `bitext_{train,val}.csv`, `synthetic_val*.csv`, `baseline_predictions_val.csv`, the DistilBERT weights (Hugging Face cache) | `distilbert_metrics.json`, `distilbert_predictions_val.csv`, `models/distilbert_seed42/` |
| LLM router | `scripts/07_llm_router.py` | `synthetic_val.csv`, `distilbert_metrics.json`, network (OpenRouter, paid, needs `OPENROUTER_API_KEY`; `--score-only` makes no calls) | `llm_predictions_val.csv`, `llm_val_meta.json` |

Not mapped yet, because they do not exist in the repo: test evaluation, ONNX export, inference (milestones M3–M5 in `docs/plan.md`). When a script for one of them lands, add a feature file for it (see `/pstack:maintain-verification-skill`). Notebooks are analysis evidence, not a user path: never re-execute `notebooks/05`–`08` (frozen, CLAUDE.md).

Feature recipes live in [features/README.md](features/README.md). Read the matching feature file before driving.

## Launch

Run from the repo root (`git rev-parse --show-toplevel`). There is nothing to keep alive: launch means install once, fetch the raw data once, and make a run folder per verification.

1. Install: `uv sync`. Ready when it exits 0.
2. Raw data: `uv run python scripts/01_download_data.py`. About 7 s on first run; prints `saved data/raw/...` per file, or `skip ...` when the file exists. Ready when the doctor's raw-data line is `OK`.
3. Run folder, one per verification, so two runs never share files:

```bash
export RUN_ID=$(date +%Y%m%d-%H%M%S)-$$
T=${TMPDIR:-/tmp}; export VERIFY_ROOT="${T%/}/hotel-router-verify/$RUN_ID"
export WORK="$VERIFY_ROOT/work" EVID="$VERIFY_ROOT/evidence"
mkdir -p "$WORK/processed" "$EVID"
echo "export RUN_ID=$RUN_ID VERIFY_ROOT=$VERIFY_ROOT WORK=$WORK EVID=$EVID" > "$VERIFY_ROOT/env"
echo "source $VERIFY_ROOT/env"
```

An agent's shell does not keep variables between tool calls: start every later command with the `source .../env` line this prints.

Scripts 02 and 03 take `--processed-dir` and `--report`; point them at `$WORK` so the committed `data/processed/` and `results/data_report.json` stay untouched and serve as the reference. Run with the default paths only when the change is meant to regenerate the committed outputs; then `git diff --stat data/processed results` is the proof (never plain `git diff`; see Evidence).

## Doctor

```bash
.agents/skills/verify-hotel-router/scripts/doctor.sh
```

Read-only. Checks the `.venv` Python is 3.12 and imports `hotel_router`, the raw Bitext sha256 matches `bitext.raw_file_sha256` in the committed report, the committed outputs exist, and `data/processed`/`results` match HEAD. Ends with `DOCTOR PASSED` (exit 0) or `DOCTOR FAILED (n)` (exit 1) with the fix on each `FAIL` line. Run it first, and again whenever an output looks wrong.

## Drive

Wrap every command in the capture helper so the proof is kept:

```bash
.agents/skills/verify-hotel-router/scripts/capture.sh "$EVID" <step-name> -- <command...>
```

It writes `$EVID/<step-name>.cmd`, `.out`, `.err`, `.exit`, prints stdout and the stderr tail, and returns the command's exit code. It refuses (exit 2) to reuse a step name in the same `$EVID`, so a re-run after a fix needs a new name such as `check-synthetic-2`. Then follow the feature file:

- [download-data](features/download-data.md): fetch raw data, re-run skips.
- [prepare-bitext](features/prepare-bitext.md): clean and split Bitext, byte-identical to the committed splits.
- [check-synthetic](features/check-synthetic.md): similarity check passes on the committed sets, fails (exit 1) on a copied Bitext message.
- [train-baseline](features/train-baseline.md): M2 baseline run, four summary lines, byte-identical outputs.
- [train-distilbert](features/train-distilbert.md): M3 fine-tuning run, scores next to the baseline, rerun agreement, health exit code.

## Evidence

Proof goes in `$EVID` (`$TMPDIR/hotel-router-verify/<RUN_ID>/evidence/`). Cleanup never deletes it. The PR's `### Evidence` shows the result (see the template below); full `.cmd`, `.out` and `.exit` go in a PR comment.

- Run the real script with its real flags. Never call `hotel_router` functions directly as proof; that is what `tests/` does.
- Capture the action (command, exit code, printed summary) and the resulting state (the files written), not only the last line.
- Check side effects: `cmp` each written file against the committed one, or read the written report section with Python and name the field that changed.
- Never print or paste message text from the held-out test set (AGENTS.md: model-building sessions never open the test files). That covers `synthetic_test*.csv` and the report's `synthetic.files.synthetic_test*` entries, whose `rejected` and `closest_bitext_0.8_to_0.9` lists carry message `text`. Read counts, `passed`, `line` and `score` only, and use `git diff --stat` (never plain `git diff`) on `results/`.
- A reproducibility claim needs `cmp` (byte-for-byte), not a row count. Seed 42 everywhere; the committed outputs are reproducible byte-for-byte.
- For a bug fix, run the same recipe on `main` (failing) and on the branch (passing), each in its own `RUN_ID`.
- `01_download_data.py` has no dry-run and always touches the network for a missing file. It never deletes or overwrites an existing file.

### PR `### Evidence` template

Evidence is what the real pipeline produced, from the PR's head commit. **Test results (pytest, test counts, test names) are never evidence**; they go under Gate. A screenshot shows a result but never decides pass or fail.

In the description, in this order:

1. **Before and after.** A model or data claim uses the table from `approval_card.py` (below), pasted unedited. Any other change shows the real output on `main` (its own `RUN_ID`) next to the branch run.
2. **Control.** Run the control the spec declared, with the same script and settings as the real run. The training scripts accept only their own file names, so put each control file under the allowed name in its own scratch `--processed-dir`. **Always also pass a scratch `--out-dir`**, and for script 05 a scratch `--model-dir` and a `--baseline-dir`: the defaults are `results/` and `models/`, so a control would overwrite the real predictions and model.
3. **Break it on purpose** (mandatory, see below): one line with the red result and the restored result.
4. One line with the capture paths (`.../hotel-router-verify/<RUN_ID>/evidence/<step>.out`); `pr_gate.py` requires it. These files are only on the author's machine, so the description must show the result itself, never only a path.

Full outputs go in a PR comment.

```bash
python3 .agents/skills/verify-hotel-router/scripts/approval_card.py \
  --model NAME=<before predictions.csv>,<after predictions.csv> \
  --control NAME=<control predictions.csv> \
  --fresh NAME=<predictions.csv made again now> \
  --pr <number, once the PR exists>
```

Repeat `--model` and `--control` as needed. The table says "recounted only, model not rerun" unless a different `--fresh` file matches byte for byte (it then says "fresh file given, identical"; the script cannot tell a rerun from a copy, so name the capture that made it), so GPU runs (99% rule) stay "recounted only" in the table: report their agreement from `scripts/06_compare_reruns.py` on its own line. Exit 1 means a control reached the real result or a fresh file differs: stop and report it, don't open the PR. The script checks saved files; it does not prove a model made them. It does not run the controls and does not compute a p-value.

Acceptance and Gate go under their own headings.

### Break it on purpose (mandatory)

A check that cannot fail proves nothing. Before claiming a feature works, show the evidence can go red:

1. Green first: the normal run, with its `cmp` or expected lines passing.
2. Break: make one small deliberate bug in the feature code in this worktree (e.g. flip a setting, change a threshold, drop a filter). Confirm with `git diff --stat src scripts`.
3. Red: re-run the same recipe under a new step name (`<step>-red`). The printed numbers or the `cmp` must differ. Many scripts still exit 0 when broken, so red is judged on the output and `cmp`, not the exit code alone.
4. Revert: `git checkout -- <file>`, check `git status --short src scripts` is clean of your bug.
5. Green again: re-run under `<step>-green`; the output and `cmp` match step 1.

If the broken run looks the same as the good run, the evidence is too weak: strengthen it before going on. Put one line with the red and the restored result in `### Evidence`, and both summaries in a PR comment. Never commit the bug.

Worked example (`train-baseline`, `"C": 1.0` to `"C": 0.001` in `src/hotel_router/baseline.py`): red gave `bitext_val: accuracy 0.1077`, `probes: 2 right`, both files `DIFFERS`, exit 0; green gave `accuracy 0.9869`, `probes: 7 right`, both files `identical`.

## Cleanup

```bash
rm -rf "$WORK"
ls "$EVID"    # the proof must still be here
```

Remove only the `$WORK` of your own `RUN_ID`. Leave `data/raw/` in place: it is gitignored, shared by later runs, and 7 s to re-fetch. If a run wrote to the default paths by mistake, restore with `git checkout -- data/processed results` after checking `git diff` shows only your run's changes. No processes are left running by any step.

## Helpers

| Helper | Invocation | Does |
| --- | --- | --- |
| `scripts/doctor.sh` | `.agents/skills/verify-hotel-router/scripts/doctor.sh` | Read-only health check, exit 1 on any `FAIL` |
| `scripts/capture.sh` | `.agents/skills/verify-hotel-router/scripts/capture.sh "$EVID" <step> -- <cmd...>` | Run a command, save cmd/out/err/exit |

## Isolation

Two verifications can run side by side: each has its own `RUN_ID` folder, and 02/03 write only where `--processed-dir`/`--report` point. The one shared path is `data/raw/` in the checkout: don't run two first-time downloads in the same worktree at once. A download cut off midway leaves a truncated file that later runs `skip`; the doctor's sha256 line catches it.
