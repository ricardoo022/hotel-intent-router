"""M4 X1: list the misses and wrong picks of the two weak reservation intents.

Reads the declared M4 predictions (no test file), keeps the synthetic_val rows, and writes
the lists (default results/m4_x1_weak_intents.json, byte-identical on rerun). Prints one
summary line per intent, then one line per listed row.

Usage: uv run python scripts/13_weak_intents.py
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from hotel_router.errors import intent_errors

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument(
        "--predictions", type=Path, default=ROOT / "results/distilbert_varied_predictions_val.csv"
    )
    args.add_argument("--out", type=Path, default=ROOT / "results/m4_x1_weak_intents.json")
    a = args.parse_args(argv)

    try:
        predictions = pd.read_csv(a.predictions, keep_default_na=False)
        errors = intent_errors(predictions)
        a.out.write_text(json.dumps(errors, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        print(error)
        return 1
    print(f"wrote {a.out}")

    for intent, found in errors["intents"].items():
        print(
            f"{intent}: gold {found['gold_rows']}, missed {len(found['missed'])}, "
            f"wrongly picked {len(found['wrongly_picked'])}"
        )
        for kind in ("missed", "wrongly_picked"):
            for row in found[kind]:
                print(
                    f"  {kind.replace('_', ' ')} {row['confidence']} gold={row['gold']} "
                    f"predicted={row['predicted']} | {row['text']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
