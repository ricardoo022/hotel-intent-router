# Prepare Bitext

Prepare Bitext cleans the raw Bitext file (template fixes, 23 intents, near-copy removal), splits it into train / val / test, prints a summary, and writes the three CSVs plus the `bitext` section of the data report, keeping the report's other sections.

## Sub-features

- `prepare-summary` prints the row counts at each step and the leakage figures.
- `prepare-splits` writes `bitext_train.csv`, `bitext_val.csv`, `bitext_test.csv` byte-identical to the committed ones.
- `prepare-report-merge` rewrites only the `bitext` section of the report; the `synthetic` section survives.

## How to get to it (user POV)

- Run `uv run python scripts/02_prepare_bitext.py` from the repo root. Flags: `--raw`, `--processed-dir`, `--report` (defaults: `data/raw/bitext/bitext_hospitality.csv`, `data/processed`, `results/data_report.json`).

## Driving it with capture.sh

Preconditions:

- Doctor passes (raw Bitext present with the expected sha256).
- `$WORK/processed` is empty, so every CSV found there afterwards was written by this run.

- **Seed the report without `bitext`.** Run `uv run python -c 'import json,sys; d=json.load(open("results/data_report.json")); d.pop("bitext"); json.dump(d, open(sys.argv[1], "w"))' "$WORK/data_report.json"`. `$WORK/data_report.json` holds only the `synthetic` section.
- **Run.** Run `.claude/skills/verify-hotel-router/scripts/capture.sh "$EVID" prepare-bitext -- uv run python scripts/02_prepare_bitext.py --processed-dir "$WORK/processed" --report "$WORK/data_report.json"`. Exit `0` in about 20 s. Stdout starts with `raw 25000 -> template fixes changed 105 rows -> near-copy removal kept 16805 (8195 removed)` and `split train 13444 / val 1680 / test 1681`, and the leakage line ends `our_split: >= 0.9: 0.0%, ...`.
- **Splits identical.** Run `for s in train val test; do cmp "$WORK/processed/bitext_$s.csv" "data/processed/bitext_$s.csv" && echo "bitext_$s identical"; done | tee "$EVID/prepare-bitext.cmp"`. Three `identical` lines, no `differ` line.
- **Report merged.** Run `cmp "$WORK/data_report.json" results/data_report.json && echo "report identical" | tee -a "$EVID/prepare-bitext.cmp"`. `report identical`: the run wrote the `bitext` section back byte-for-byte and kept `synthetic`.

## Gotchas

- Without the flags the script overwrites the committed `data/processed/bitext_*.csv` and `results/data_report.json`. Use the defaults only when regenerating them is the point; the proof is then `git diff --stat data/processed results` (never plain `git diff`: the report holds test-set message text).
- Copying the committed report into `$WORK` unchanged would make the report `cmp` pass even if the script wrote nothing. Always drop the `bitext` section first.
- A missing `--raw` file ends in a `FileNotFoundError` traceback, not a friendly message. Run the doctor first.
- The safety stop (any same-intent pair between parts at similarity >= 0.9 stops the run and writes nothing) cannot be reached with the real data; `tests/test_prepare_bitext.py` covers it. Don't claim it as verified from this recipe.
