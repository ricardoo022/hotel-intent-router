"""Fit the M2 baseline and score it on the validation sets (plan M2, B1).

TF-IDF word features + logistic regression with the fixed settings in
hotel_router.baseline.SETTINGS, fitted on one training file (--train-file, default
bitext_train). Reads only that file, bitext_val, synthetic_val and synthetic_val_probes;
never a test file.

Writes {name}_metrics.json and {name}_predictions_val.csv to the output folder (--name,
default baseline; the committed names are reserved for their training file).

Usage: uv run python scripts/04_train_baseline.py
"""

import argparse
from pathlib import Path

from hotel_router.baseline import TRAIN_FILE, name_problem, run, write_outputs

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args.add_argument("--train-file", default=TRAIN_FILE)
    args.add_argument("--name", default="baseline", help="prefix of the output files")
    a = args.parse_args()
    if problem := name_problem(a.name, a.train_file, other_model="distilbert"):
        args.error(problem)

    result = run(a.processed_dir, a.train_file)
    for path in write_outputs(result, a.out_dir, a.name):
        print(f"wrote {path}")
    m = result.metrics
    for name in ("bitext_val", "synthetic_val"):
        print(f"{name}: accuracy {m[name]['accuracy']}, macro-F1 {m[name]['macro_f1']}")
    print(f"synthetic_val off-list AUROC: {m['synthetic_val']['off_list_auroc']}")
    p = m["synthetic_val_probes"]
    print(f"probes: {p['right']} right, {p['wrong']} wrong of {p['rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
