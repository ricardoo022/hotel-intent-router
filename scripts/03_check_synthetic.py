"""Check the synthetic sets and write the `synthetic` data report (plan M1.2, B1).

Reads whichever of synthetic_val, synthetic_val_probes, synthetic_test,
synthetic_test_probes exist in the processed folder. Always writes the report;
exits with code 1 if any message is too similar (>= 0.9) to Bitext, to another
synthetic file, or to another message in its own file.

The similarity tool is always fitted on the 25,000 cleaned Bitext messages,
the same fit as M1.1; this script has no way to fit it on anything else.
The variety comparison uses the deduplicated Bitext train file.

Usage: uv run python scripts/03_check_synthetic.py
"""

import argparse
import sys
from pathlib import Path

from hotel_router.synthetic import (
    FILES,
    build_reference,
    load_review,
    load_synthetic,
    synthetic_report,
    write_report,
)

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--raw", type=Path, default=ROOT / "data/raw/bitext/bitext_hospitality.csv")
    args.add_argument("--bitext-train", type=Path, default=ROOT / "data/processed/bitext_train.csv")
    args.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args.add_argument("--report", type=Path, default=ROOT / "results/data_report.json")
    a = args.parse_args()

    files = {
        name: load_synthetic(path, probes=name.endswith("_probes"))
        for name in FILES
        if (path := a.processed_dir / f"{name}.csv").exists()
    }
    if not files:
        print(f"no synthetic files in {a.processed_dir}; nothing checked, report unchanged")
        return 1

    for path in sorted(a.processed_dir.glob("*_review.json")):
        set_name = path.name.removesuffix("_review.json")
        if set_name not in files or set_name.endswith("_probes"):
            print(
                f"{path.name}: no matching set file (probe files have no review); "
                "remove or rename it"
            )
            return 1
    reviews = {
        name: load_review(path, a.processed_dir / f"{name}.csv")
        for name in files
        if (path := a.processed_dir / f"{name}_review.json").exists()
    }
    for name in files:
        if not name.endswith("_probes") and name not in reviews:
            print(
                f"warning: {name} has no review record ({name}_review.json): "
                "blind check not recorded"
            )
    report = synthetic_report(build_reference(a.raw, a.bitext_train), files, reviews)
    write_report(report, a.report)

    for name, f in report["files"].items():
        b = f["bitext_check"]
        print(
            f"{name}: {f['rows']} rows ({f['off_list']} off-list)"
            f" | too similar to Bitext {len(b['rejected'])}"
            f" (second pass only {len(b['rejected_by_second_pass_only'])})"
            f" | within file {len(f['within_file'])}"
            f" | closest Bitext 0.8-0.9: {len(b['closest_bitext_0.8_to_0.9'])}"
            f" ({b['share_closest_bitext_0.8_to_0.9']:.1%})"
        )
    for pair, hits in report["between_files"].items():
        print(f"{pair}: {len(hits)} pairs too similar")
    print("PASSED" if report["passed"] else "FAILED: see the 'synthetic' section of", a.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
