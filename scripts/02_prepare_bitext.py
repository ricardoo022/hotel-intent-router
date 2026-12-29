"""Clean and split Bitext; write the three CSVs and the `bitext` data report (plan M1.1, B3 + B4).

Stops and writes nothing if a same-intent message pair between parts is >= 0.9 similar.

Usage: uv run python scripts/02_prepare_bitext.py
"""

import argparse
from pathlib import Path

from hotel_router.bitext import bitext_report, prepare, write_outputs

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--raw", type=Path, default=ROOT / "data/raw/bitext/bitext_hospitality.csv")
    args.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args.add_argument("--report", type=Path, default=ROOT / "results/data_report.json")
    a = args.parse_args()

    p = prepare(a.raw)
    report = bitext_report(p)
    write_outputs(p, report, a.processed_dir, a.report)

    rows, shares = report["rows"], report["test_share_with_same_intent_train_message_at_least"]
    print(
        f"raw {rows['raw']} -> template fixes changed "
        f"{report['removed']['template_fixes_rows_changed']} rows"
        f" -> near-copy removal kept {rows['after_near_copy_removal']} "
        f"({report['removed']['near_copy_removal']} removed)"
    )
    print(f"split train {rows['train']} / val {rows['val']} / test {rows['test']}")
    print(
        "highest same-intent similarity between parts:",
        {k: round(v, 4) for k, v in report["highest_same_intent_similarity_between_parts"].items()},
    )
    for split_name, by_level in shares.items():
        print(
            f"test with a same-intent train message, {split_name}:",
            ", ".join(f">= {lvl}: {v:.1%}" for lvl, v in by_level.items()),
        )
    print(
        f"wrote {a.processed_dir}/bitext_{{train,val,test}}.csv "
        f"and the 'bitext' section of {a.report}"
    )


if __name__ == "__main__":
    main()
