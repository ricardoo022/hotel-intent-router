# hotel-router verification map

This directory is the maintained source for verifying the user-facing behavior of the hotel-intent-router pipeline. Read the index before driving, then use the matching feature file as the recipe.

## Baseline preconditions

- Run from the repo root. `uv sync` has exited 0.
- `.claude/skills/verify-hotel-router/scripts/doctor.sh` ends with `DOCTOR PASSED`.
- `RUN_ID`, `WORK` and `EVID` are exported and `$WORK/processed` and `$EVID` exist (SKILL.md, Launch step 3).
- Never write to the committed `data/processed/` or `results/data_report.json` unless the change is meant to regenerate them.

## Driving conventions

- Start every recipe from the baseline state unless its preconditions say otherwise.
- Run every command through `.claude/skills/verify-hotel-router/scripts/capture.sh "$EVID" <step> -- <command...>`.
- Treat every command as literal. Keep quoted paths and flags unchanged.
- Point scripts 02 and 03 at `$WORK` with `--processed-dir` and `--report`.
- Expected numbers below are from commit `02acc5f`. A change meant to alter them proves the new values against a run of the same recipe on `main`.

## Proof and skip reporting

- CLI proof is the command, stdout, stderr and exit code (`$EVID/<step>.{cmd,out,err,exit}`).
- File proof is `cmp` against the committed file, or the changed field read back from the written JSON.
- Record the feature ID and the step name with every artifact.
- Report an unreachable path with the attempted command and the unmet precondition.
- Do not report a skipped entry point as verified through a different path.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior. It then uses exactly four H2 sections in this order.

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with capture.sh` starts with `Preconditions:` and uses labeled bullets that pair each user action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

Keep implementation details out of the map. Name only user paths, required state, commands, and observable proof.

## Features

- [Download data](./download-data.md) covers the first fetch, the re-run skip, and the truncated-file trap.
- [Prepare Bitext](./prepare-bitext.md) covers cleaning, splitting, the printed summary, byte-identical outputs, and the report merge.
- [Check synthetic](./check-synthetic.md) covers the passing check on the committed sets, the failing check on a copied Bitext message, and the review-record warning.
- [Train baseline](./train-baseline.md) covers the M2 baseline run, its four summary lines, and byte-identical outputs.
- [Train DistilBERT](./train-distilbert.md) covers the M3 fine-tuning run, its summary lines, the rerun agreement and the health exit code.
