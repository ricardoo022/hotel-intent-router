"""Write the brief for the non-Claude writer of varied training data (plan M3 B2).

Reads only the labelling guide and the `shortcut` column of the validation
probes. Give the written file to the writer model in a fresh session with
nothing else.

Usage: uv run python scripts/07_write_varied_brief.py
"""

import argparse
import sys
from pathlib import Path

from hotel_router.varied import build_brief, shortcut_words

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--guide", type=Path, default=ROOT / "docs/labelling-guide.md")
    args.add_argument(
        "--probes", type=Path, default=ROOT / "data/processed/synthetic_val_probes.csv"
    )
    args.add_argument("--out", type=Path, default=ROOT / "data/varied/writer_brief.txt")
    a = args.parse_args()

    brief = build_brief(a.guide, a.probes)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(brief, encoding="utf-8", newline="\n")
    print(f"wrote {a.out} ({len(shortcut_words(a.probes))} shortcut words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
