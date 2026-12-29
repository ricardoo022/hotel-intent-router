# Check synthetic

Check synthetic compares each synthetic file against the Bitext messages, against the other synthetic files, and within itself, prints one line per file and per file pair, writes the `synthetic` section of the data report, and exits 1 when any message is too similar (>= 0.9).

## Sub-features

- `check-pass` the committed val, test and probe files pass: exit 0, last stdout line starts `PASSED`.
- `check-fail` a synthetic message copied from Bitext is rejected: exit 1, last stdout line starts `FAILED`, the report names the line.
- `check-review-warning` a set file with no `<set>_review.json` prints a warning but is still checked.
- `check-report-merge` only the `synthetic` section of the report is rewritten; `bitext` survives.

## How to get to it (user POV)

- Run `uv run python scripts/03_check_synthetic.py` from the repo root. Flags: `--raw`, `--bitext-train`, `--processed-dir`, `--report` (defaults: `data/raw/bitext/bitext_hospitality.csv`, `data/processed/bitext_train.csv`, `data/processed`, `results/data_report.json`).

## Driving it with capture.sh

Preconditions:

- Doctor passes.
- For `check-pass`: `$WORK/processed` holds copies of the committed synthetic files. Run `cp data/processed/synthetic_* "$WORK/processed/"`.
- For `check-fail`: a second run folder, `$WORK/fail/processed`, holds only a copy of `synthetic_val.csv`.

- **Seed the report without `synthetic`.** Run `uv run python -c 'import json,sys; d=json.load(open("results/data_report.json")); d.pop("synthetic"); json.dump(d, open(sys.argv[1], "w"))' "$WORK/data_report.json"`.
- **Passing check.** Run `.agents/skills/verify-hotel-router/scripts/capture.sh "$EVID" check-synthetic -- uv run python scripts/03_check_synthetic.py --processed-dir "$WORK/processed" --report "$WORK/data_report.json"`. Exit `0` in about 4 s. Stdout has `synthetic_val: 280 rows (50 off-list) | too similar to Bitext 0`, `synthetic_test: 530 rows (100 off-list) | too similar to Bitext 0`, six `0 pairs too similar` lines, and its last stdout line (above the `--- check-synthetic exit 0` footer) starts with `PASSED`.
- **Report merged.** Run `cmp "$WORK/data_report.json" results/data_report.json && echo "report identical" | tee "$EVID/check-synthetic.cmp"`. `report identical`.
- **Failing check.** Run `mkdir -p "$WORK/fail/processed" && cp data/processed/synthetic_val.csv "$WORK/fail/processed/" && echo 'wanna know more about dogs in the cacommodation will ya find some information,bring_pets,' >> "$WORK/fail/processed/synthetic_val.csv"` (that text is the first row of `data/processed/bitext_train.csv`). Then run `.agents/skills/verify-hotel-router/scripts/capture.sh "$EVID" check-synthetic-fail -- uv run python scripts/03_check_synthetic.py --processed-dir "$WORK/fail/processed" --report "$WORK/fail/data_report.json"`. Exit `1`. Stdout has `warning: synthetic_val has no review record`, `synthetic_val: 281 rows (50 off-list) | too similar to Bitext 1`, and its last stdout line (above the `--- check-synthetic-fail exit 1` footer) starts with `FAILED`.
- **Failure named.** Run `uv run python -c 'import json,sys; r=json.load(open(sys.argv[1]))["synthetic"]; x=r["files"]["synthetic_val"]["bitext_check"]["rejected"][0]; print(r["passed"], x["line"], x["score"])' "$WORK/fail/data_report.json" | tee "$EVID/check-synthetic-fail.report"`. Prints `False 282 1.0`.

## Gotchas

- `synthetic_test*.csv` is the held-out main test set. Model-building sessions never open it (AGENTS.md). Copy it and let the script read it, but never print, `cat`, `head` or `grep` its rows; the script's per-file summary prints counts only. The written report also holds test message text (`synthetic.files.synthetic_test*.bitext_check.rejected[].text` and `closest_bitext_0.8_to_0.9[].text`): read only counts, `passed`, `line` and `score` from it, and never `git diff` (without `--stat`) the report.
- The script reads every `*_review.json` in `--processed-dir`. A review file without its set file stops the run with exit `1` and a `no matching set file` line before any check runs.
- `--bitext-train` defaults to the committed `data/processed/bitext_train.csv`, not `$WORK`. To check against a freshly prepared split, pass `--bitext-train "$WORK/processed/bitext_train.csv"`.
- An empty `--processed-dir` prints `no synthetic files in ...; nothing checked, report unchanged` and exits `1`. That is not a similarity failure.
- The report is always written, even when the check fails.
