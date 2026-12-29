"""Check the fixed rules of a PR description, before any AI reads it.

Usage: check_description.py <body-file>

Rules (run-item, "PR description layout"):
  - the headings below, in this order, each with something under it
  - under 40 lines with text and at most 550 words, tables included
    (the "Generated with Claude Code" line is not counted)
  - no test results under ### Evidence (they go under ### Gate)

It cannot tell whether the text is clear or true: that is the fresh reader's job.
Exit 0: all rules met. Exit 1: a rule is broken. Exit 2: the file can't be read.
"""

import re
import sys
from pathlib import Path

HEADINGS = (
    "## Why",
    "## What changed",
    "## Verification",
    "### Evidence",
    "### Acceptance",
    "### Gate",
    "## Not proven and risk",
)
MAX_WORDS = 550
MAX_LINES = 39
ATTRIBUTION = re.compile(
    r"^🤖 Generated with \[Claude Code\]\(https://claude\.com/claude-code\)[ \t]*$", re.M
)
# GitHub doesn't show HTML comments, so they can't hold any part of the description.
HIDDEN = re.compile(r"<!--.*?(?:-->|\Z)", re.S)
CODE_BLOCK = re.compile(r"^```.*?(?:^```|\Z)", re.S | re.M)
# A capture path is a location, not a result, even if it has "test" in it.
CAPTURE_PATH = re.compile(r"[^\s`'\"()|]*hotel-router-verify/[^\s`'\"()|]+")
TEST_RESULT = re.compile(
    r"\bpytest\b|\btest_\w+\b(?!=)|\btests/\S+|\b\d+\s+(?:tests?\s+)?passed\b"
    r"|\btests?\s+(?:all\s+)?pass(?:ed|es)?\b|\bunit\s+tests?\b",
    re.I,
)


def sections(body: str) -> list[tuple[str, str]]:
    """(heading, text up to the next known heading). Other headings stay inside it."""
    known = "|".join(re.escape(h) for h in HEADINGS)
    parts = re.split(rf"^({known})[ \t]*$", body, flags=re.M)
    return [(parts[i], parts[i + 1]) for i in range(1, len(parts), 2)]


def clean(text: str) -> str:
    return ATTRIBUTION.sub("", HIDDEN.sub("", text.replace("\r\n", "\n")))


def without_code_blocks(body: str) -> str:
    return CODE_BLOCK.sub("", body)


def length_problems(body: str) -> list[str]:
    """The only rules the user may waive for one PR."""
    lines, words = counts(body)
    out = []
    if lines > MAX_LINES:
        out.append(f"{lines} lines with text, limit is {MAX_LINES}")
    if words > MAX_WORDS:
        out.append(f"{words} words, limit is {MAX_WORDS}")
    return out


def layout_problems(body: str) -> list[str]:
    out = []
    found = sections(body)
    names = [name for name, _ in found]
    for i, (name, text) in enumerate(found):
        # A heading may hold only its subheadings, as ## Verification does.
        has_sub = name.startswith("## ") and i + 1 < len(found) and names[i + 1].startswith("###")
        if not text.strip() and not has_sub:
            out.append(f"{name} is empty")
        if name == "### Evidence" and TEST_RESULT.search(CAPTURE_PATH.sub("", text)):
            out.append("test results under ### Evidence: move them to ### Gate")
    missing = [h for h in HEADINGS if h not in names]
    out += [f"missing heading {h}" for h in missing]
    if not missing and names != list(HEADINGS):
        out.append(f"headings are repeated or out of order, expected: {', '.join(HEADINGS)}")
    return out


def counts(body: str) -> tuple[int, int]:
    return sum(1 for line in body.splitlines() if line.strip()), len(body.split())


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        text = Path(sys.argv[1]).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        print(f"can't read the description: {e}", file=sys.stderr)
        return 2
    body = clean(text)
    lines, words = counts(body)
    print(f"{lines} lines with text, {words} words")
    found = layout_problems(body) + length_problems(body)
    for problem in found:
        print(f"FAIL: {problem}")
    if not found:
        print("OK: fixed rules met (clarity and truth are not checked)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
