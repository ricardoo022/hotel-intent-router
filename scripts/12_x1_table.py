"""Build and print the M3 X1 table: DistilBERT seeds against the baseline, two training rows.

Reads only results/ and the two config files (no data file, no test file). Writes the table
(default results/x1_table.json, byte-identical on rerun) and prints one line per cell, each
row's layer-1 verdict and layer-2 gap, then the M4 row and the M3 layer-1 verdict.

Usage: uv run python scripts/12_x1_table.py
"""

import argparse
from pathlib import Path

from hotel_router.table import build_table, write_table

ROOT = Path(__file__).resolve().parent.parent


def _spread(stat: dict) -> str:
    return f"{stat['mean']} +/- {stat['sd']}"


def _line(key: str, model: str, f1: str, cell: dict) -> str:
    low, high = cell["ci95"]
    return (
        f"{key} {model}: macro-F1 {f1}, CI [{low}, {high}], accuracy {cell['accuracy']}, "
        f"AUROC {cell['off_list_auroc']}, probes {cell['probes_right']}/{cell['probes_rows']}"
    )


def main(argv: list[str] | None = None) -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args.add_argument("--config", type=Path, default=ROOT / "configs/distilbert_b1.json")
    args.add_argument("--seeds-file", type=Path, default=ROOT / "configs/x1_seeds.json")
    args.add_argument("--out", type=Path, default=ROOT / "results/x1_table.json")
    a = args.parse_args(argv)

    try:
        table = build_table(a.results_dir, a.config, a.seeds_file)
    except ValueError as error:
        print(error)
        return 1
    print(f"wrote {write_table(table, a.out)}")

    declared = str(table["declared_seed"])
    for key, row in table["rows"].items():
        base = row["baseline"]
        print(_line(key, "baseline", str(base["macro_f1"]), base))
        summary = row["summary"]
        cell = row["distilbert"][declared]
        f1 = (
            f"{_spread(summary['macro_f1'])} over {len(row['distilbert'])} seeds; "
            f"seed {declared}: macro-F1 {cell['macro_f1']}"
        )
        print(_line(key, "distilbert", f1, cell))
        layer2 = row["layer2"]
        print(
            f"{key}: layer 1 {summary['others_passing']}/{summary['others']} other seeds pass, "
            f"verdict {summary['verdict']}; layer 2 gap {layer2['gap_points']} points, "
            f"band {layer2['band']}"
        )
    print(f"M4 row: {table['m4_row']}")
    print(f"m3_layer1: {table['m3_layer1']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
