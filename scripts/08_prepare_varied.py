"""Check the written training data and combine it with Bitext train (plan M3 B2).

Drops near copies within the written file and every row too similar (>= 0.9) to
a validation or test message, then writes varied_train.csv,
bitext_varied_train.csv and the report's `varied` section. Never prints message
text, and for dropped rows only counts: nothing identifies them. Input-check
errors name the line (they run before any held-out comparison).

Usage: uv run python scripts/08_prepare_varied.py
"""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

from hotel_router.synthetic import build_reference
from hotel_router.varied import (
    check_raw_bitext,
    load_held_out,
    load_meta,
    load_written,
    prepare,
    write_outputs,
)

ROOT = Path(__file__).resolve().parent.parent


def run(a: argparse.Namespace) -> None:
    check_raw_bitext(a.raw, a.report)
    written = load_written(a.written)
    meta = load_meta(a.meta)
    held_out = load_held_out(a.processed_dir)
    train_path = a.processed_dir / "bitext_train.csv"
    result = prepare(
        build_reference(a.raw, train_path),
        written,
        pd.read_csv(train_path, dtype=str, keep_default_na=False),
        held_out,
        writer=meta,
        written_sha256=hashlib.sha256(a.written.read_bytes()).hexdigest(),
    )
    paths = write_outputs(result, train_path, a.processed_dir, a.report)

    r = result.report
    print(f"rows written: {r['rows_written']}, kept: {r['rows_kept']}")
    print(f"dropped within file: {r['dropped_within_file']}")
    for name, count in r["dropped_leakage"].items():
        print(f"dropped, {name}: {count}")
    print(f"dropped by the leakage check, unique rows: {r['dropped_leakage_rows']}")
    for name, band in r["band_0.8_to_0.9"].items():
        print(f"kept 0.8-0.9 to {name}: {band['rows']} ({band['share']:.1%})")
    for label, near in r["near_bitext_train"].items():
        print(f"kept near Bitext train, {label}: {near['rows']} ({near['share']:.1%})")
    print(f"lowest per-intent count: {min(r['per_intent_kept'].values())}")
    for path in paths:
        print(f"wrote {path}")


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--written", type=Path, default=ROOT / "data/varied/written.csv")
    args.add_argument("--meta", type=Path, default=ROOT / "data/varied/writer_meta.json")
    args.add_argument("--raw", type=Path, default=ROOT / "data/raw/bitext/bitext_hospitality.csv")
    args.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args.add_argument("--report", type=Path, default=ROOT / "results/data_report.json")
    try:
        run(args.parse_args())
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    except Exception as e:
        # No traceback: it could quote a held-out or written cell.
        print(f"unexpected error: {type(e).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
