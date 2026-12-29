#!/usr/bin/env python3
"""Each spec index lists exactly the items in its folder, each with a valid status.

Checks docs/design-docs/index.md and docs/product-specs/index.md. The rule is in
.claude/skills/writing-specs/SKILL.md. Stdlib only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

FOLDERS = {"docs/design-docs": ".md", "docs/product-specs": ".html"}
STATUSES = {"draft", "approved", "verified"}
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
PIPE = re.compile(r"(?<!\\)\|")
SEPARATOR = re.compile(r"[|:\-\s]+")


def items_on_disk(folder: Path, suffix: str) -> set[str]:
    return {p.stem for p in folder.glob(f"*{suffix}") if p.is_file() and p.stem != "index"}


def clean(cell: str) -> str:
    return LINK.sub(r"\1", cell).replace("`", "").strip()


def index_rows(text: str) -> list[tuple[str, str]]:
    """(item id, status) per body row of the first markdown table."""
    table: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            table.append(line.strip())
        elif table:
            break
    rows = []
    for line in table[1:]:  # table[0] is the header
        if SEPARATOR.fullmatch(line):
            continue
        cells = [c.strip() for c in PIPE.split(line.strip("|"))]
        if len(cells) >= 2:
            rows.append((clean(cells[0]), clean(cells[1]).lower()))
    return rows


def problems(root: Path) -> list[tuple[str, str]]:
    """(index path, text) for each mismatch."""
    found = []
    for folder, suffix in FOLDERS.items():
        index = f"{folder}/index.md"
        if not (root / index).is_file():
            found.append((index, f"{index} is missing"))
            continue
        pairs = index_rows((root / index).read_text(encoding="utf-8"))
        rows = dict(pairs)
        on_disk = items_on_disk(root / folder, suffix)
        seen: set[str] = set()
        for item, _ in pairs:
            if item in seen:
                found.append((index, f"{index}: more than one row for `{item}`"))
            seen.add(item)
        for item in sorted(on_disk - rows.keys()):
            found.append((index, f"{index}: no row for `{item}`"))
        for item in sorted(rows.keys() - on_disk):
            found.append((index, f"{index}: row `{item}` has no {item}{suffix}"))
        for item, status in rows.items():
            if status not in STATUSES:
                text = (
                    f"{index}: row `{item}` has status `{status}` (use draft, approved or verified)"
                )
                found.append((index, text))
    return found


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    found = problems(Path(args.root))
    for index, text in found:
        print(f"::error file={index}::{text}")
    if found:
        return 1
    print("OK: spec indexes match their folders")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
