#!/usr/bin/env python3
"""Every spec a PR adds or changes needs a `## PR plan` table with a numeric estimate per row.

`--base <sha>` checks the specs changed since the PR forked; file arguments are checked as they
are on disk. The rule is in .claude/skills/writing-specs/SKILL.md. Stdlib only.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from pr_size import FAIL_OVER, WARN_OVER

SPECS = "docs/superpowers/specs/"
DESIGNS = "docs/design-docs/"
COLUMN = "estimated code lines"
# A backtick fence has no other backtick on its line (that is inline code).
FENCE = re.compile(r"^[ \t]*(`{3,}(?=[^`]*$)|~{3,})")
SECTION = re.compile(r"^## PR plan[ \t]*$(.*?)(?=^#{1,6} |\Z)", re.M | re.S)
TABLE = re.compile(r"(?:^[ \t]*\|.*(?:\n|\Z))+", re.M)
NUMBER = re.compile(r"[~≈]?\s*(\d{1,3}(,\d{3})+|\d+)")


def cells(row: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", row.strip().strip("|"))]


def visible(text: str) -> str:
    """The text without code fences and without comments that start a line."""
    kept, fence, comment = [], "", False
    for line in text.splitlines():
        mark = FENCE.match(line)
        if fence:  # closed by the same character, at least as long, with nothing after it
            if mark and mark[1].startswith(fence) and line.strip() == mark[1]:
                fence = ""
        elif comment:
            comment = "-->" not in line
        elif mark:
            fence = mark[1]
        elif line.lstrip().startswith("<!--"):
            comment = "-->" not in line
        else:
            kept.append(line)
    return "\n".join(kept)


def estimate(cell: str) -> int:
    """The number in an estimate cell: `~250` is 250, `1,000` is 1000."""
    return int(re.sub(r"[~≈\s,]", "", cell))


def plan_rows(text: str) -> list[tuple[str, int]]:
    """(first cell, estimate) of each PR plan row; call only on a plan `problem` accepted."""
    section = SECTION.search(visible(text))
    header, *rest = TABLE.findall(section.group(1))[0].splitlines()
    at = [name.lower() for name in cells(header)].index(COLUMN)
    rows = [cells(r) for r in rest if set(r.strip()) - set("|-: ")]
    return [(row[0], estimate(row[at])) for row in rows]


def problem(text: str) -> str | None:
    """What is wrong with the spec's PR plan, or None."""
    section = SECTION.search(visible(text))
    if not section:
        return "no `## PR plan` section"
    tables = TABLE.findall(section.group(1))
    if not tables:
        return "no table under `## PR plan`"
    if len(tables) > 1:
        return "more than one table under `## PR plan` (rows after a blank line are not read)"
    header, *rest = tables[0].splitlines()
    names = [name.lower() for name in cells(header)]
    if COLUMN not in names:
        return "no `Estimated code lines` column in the PR plan table"
    rows = [cells(r) for r in rest if set(r.strip()) - set("|-: ")]  # not the |---| line
    if not rows:
        return "the PR plan table has no rows"
    at = names.index(COLUMN)
    for row in rows:
        if len(row) <= at or not NUMBER.fullmatch(row[at]):
            return f"PR plan row `{row[0]}` has no numeric estimate (like `250` or `~250`)"
    for name, lines in plan_rows(text):
        if lines > FAIL_OVER:
            return (
                f"PR plan row `{name}` estimates {lines} code lines, over {FAIL_OVER}; "
                "split it into smaller rows"
            )
    return None


def warning(text: str) -> str | None:
    """A row over the warn limit of a plan with no problem, or None."""
    if problem(text):
        return None
    for name, lines in plan_rows(text):
        if lines > WARN_OVER:
            return (
                f"PR plan row `{name}` estimates {lines} code lines, over {WARN_OVER}; "
                "consider splitting it"
            )
    return None


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def changed_specs(base: str, head: str) -> dict[str, str]:
    """Text at `head` of each spec added or modified since the PR forked."""
    names = git(
        "diff", "--name-only", "-z", "--no-renames", "--diff-filter=AM", f"{base}...{head}"
    ).split("\0")
    return {
        n: git("show", f"{head}:{n}")
        for n in names
        if n.startswith((SPECS, DESIGNS)) and n.endswith(".md") and not n.endswith("/index.md")
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="spec files on disk")
    parser.add_argument("--base")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args(argv)
    if bool(args.files) == bool(args.base):
        parser.error("give spec files or --base, not both")

    if args.base:
        specs = changed_specs(args.base, args.head)
    else:
        specs = {f: Path(f).read_text(encoding="utf-8") for f in args.files}
    if not specs:
        print("No spec added or changed.")
    failed = 0
    for name, text in specs.items():
        if reason := problem(text):
            print(f"::error file={name}::{reason}. See writing-specs, 'PR plan'.")
            failed = 1
        else:
            if note := warning(text):
                print(f"::warning file={name}::{note}. See writing-specs, 'PR plan'.")
            print(f"OK: {name}")
    return failed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
