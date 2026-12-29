"""Compare two runs of the same model's validation predictions (plan M3, B1 rerun rule).

Rows are matched by (set, text). Prints the share of rows with the same predicted intent
and the largest confidence difference; exits 1 if the share is under 99% or the files do
not hold the same rows. With --write, also saves the record as JSON.

Usage: uv run python scripts/06_compare_reruns.py FIRST.csv SECOND.csv [--note TEXT]
           [--write results/distilbert_rerun_check.json]
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from hotel_router.compare import rerun_agreement


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _file_record(path: Path) -> dict:
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("first", type=Path)
    args.add_argument("second", type=Path)
    args.add_argument("--note", help="what the comparison does and does not show")
    args.add_argument("--write", type=Path, help="save the record as JSON")
    a = args.parse_args()

    try:
        r = rerun_agreement(_read(a.first), _read(a.second))
    except ValueError as error:
        print(f"RERUN FILES DO NOT MATCH: {error}")
        return 1
    print(f"same predicted intent: {r['rows_same']} of {r['rows']} rows ({r['share_same']:.4%})")
    print(f"largest confidence difference: {r['largest_confidence_difference']:.6f}")
    print(f"rerun rule (>= {r['min_share_same']:.0%}):", "PASS" if r["passed"] else "FAIL")
    for name, part in r["per_set"].items():
        print(f"  {name}: {part['rows_same']} of {part['rows']} rows ({part['share_same']:.4%})")
    if a.write:
        record = {
            "first": _file_record(a.first),
            "second": _file_record(a.second),
            "note": a.note,
            **r,
        }
        record["largest_confidence_difference"] = round(r["largest_confidence_difference"], 6)
        record["share_same"] = round(r["share_same"], 6)
        for part in record["per_set"].values():
            part["share_same"] = round(part["share_same"], 6)
        a.write.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
