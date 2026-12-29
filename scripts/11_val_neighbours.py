"""Score the four models on val messages near and far from the new training rows (plan M3 B2).

A val in-list message is "near" if either similarity score against any varied_train row is
>= 0.8. Also tests each model's two training sets against each other (exact McNemar).
Reads raw Bitext, bitext_train, varied_train, synthetic_val and the four predictions
files; never a test file. Writes b2_val_neighbours.json and prints the same numbers,
never message text.

Usage: uv run python scripts/11_val_neighbours.py
"""

import argparse
import json
import sys
from pathlib import Path

from hotel_router.neighbours import run
from hotel_router.synthetic import build_reference

ROOT = Path(__file__).resolve().parent.parent


def _percent(share: float | None) -> str:
    return "no rows" if share is None else f"{share:.1%}"


def report(a: argparse.Namespace) -> None:
    ref = build_reference(a.raw, a.processed_dir / "bitext_train.csv")
    result = run(ref, a.processed_dir, a.results_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"val in-list rows: {result['rows']}, near a new training row "
        f"(>= {result['threshold']}): {result['near_rows']}"
    )
    for name, m in result["models"].items():
        print(
            f"{name}: near {m['near_right']} right ({_percent(m['near_accuracy'])}), "
            f"far {m['far_right']} right ({_percent(m['far_accuracy'])})"
        )
    for name, test in result["paired_between_training_sets"].items():
        print(
            f"{name}, only varied right: {test['only_varied_right']}, only Bitext right: "
            f"{test['only_bitext_right']}, McNemar exact p = {test['p_value']:.3g}"
        )
    print(f"wrote {a.out}")


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--raw", type=Path, default=ROOT / "data/raw/bitext/bitext_hospitality.csv")
    args.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args.add_argument("--out", type=Path, default=ROOT / "results/b2_val_neighbours.json")
    try:
        report(args.parse_args())
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    except Exception as e:
        # No traceback: it could quote a message.
        print(f"unexpected error: {type(e).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
