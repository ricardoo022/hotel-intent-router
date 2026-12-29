#!/usr/bin/env python3
"""PR size check: lines added + deleted under src/, scripts/ and tests/, against the base.

Over WARN_OVER: passes with a warning. Over FAIL_OVER: fails, unless the PR has the label
`big-change` and its description has a `Big change reason:` line. Stdlib only.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CODE_DIRS = ("src/", "scripts/", "tests/")
WARN_OVER = 400
FAIL_OVER = 600
LABEL = "big-change"
# Text on the same line; a leftover `<why>` placeholder is not a reason.
REASON = re.compile(r"^Big change reason:[ \t]*([^<\s].*?)\s*$", re.M)
COMMENT = re.compile(r"<!--.*?-->", re.S)


def git_diff(*args: str) -> str:
    return subprocess.run(
        ["git", "diff", *args], check=True, capture_output=True, text=True, errors="replace"
    ).stdout


def patch_lines(revisions: str, paths: list[str]) -> int:
    """Added + deleted lines of one file, read from its patch as text."""
    patch = git_diff("--text", "-M", "-U0", revisions, "--", *paths)
    hunks = patch.partition("\n@@")[2]  # past the ---/+++ header
    return sum(line.startswith(("+", "-")) for line in hunks.split("\n"))


def code_lines(base: str, head: str) -> dict[str, int]:
    """Changed lines per code file, counted from where the PR forked (`base...head`)."""
    revisions = f"{base}...{head}"
    fields = iter(git_diff("--numstat", "-z", "-M", revisions).split("\0"))
    files = {}
    for record in fields:
        if not record:
            continue
        added, deleted, path = record.split("\t", 2)
        paths = [path] if path else [next(fields), next(fields)]  # a rename: old, new
        if not any(p.startswith(CODE_DIRS) for p in paths):
            continue
        if added != "-":
            files[paths[-1]] = int(added) + int(deleted)
        elif paths[-1].endswith(".py"):
            # "-" means git treats the file as binary, which a .gitattributes line can
            # claim about any file.
            files[paths[-1]] = patch_lines(revisions, paths)
    return files


def verdict(total: int, labels: list[str], body: str) -> tuple[str, str]:
    """("ok" | "warning" | "error", message)."""
    if total <= WARN_OVER:
        return "ok", f"Within the {WARN_OVER}-line target."
    if total <= FAIL_OVER:
        return "warning", f"{total} code lines is over the {WARN_OVER}-line target."
    reason = REASON.search(COMMENT.sub("", body))
    if LABEL in labels and reason:
        return "warning", f"{total} code lines, allowed by `{LABEL}`: {reason.group(1)}"
    return "error", (
        f"{total} code lines is over the {FAIL_OVER}-line limit. Split the PR, or add the label "
        f"`{LABEL}` and a `Big change reason: <why>` line to the description."
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--event", help="GitHub's pull_request event file (label, description)")
    args = parser.parse_args(argv)

    pr = json.loads(Path(args.event).read_text())["pull_request"] if args.event else {}
    labels = [label["name"] for label in pr.get("labels", [])]
    files = code_lines(args.base, args.head)
    total = sum(files.values())
    level, message = verdict(total, labels, pr.get("body") or "")

    head_line = f"Code lines: {total} (added + deleted under {', '.join(CODE_DIRS)})"
    rows = [f"{n:>6}  {path}" for path, n in sorted(files.items(), key=lambda f: -f[1])]
    print("\n".join([head_line, *rows]))
    print(message if level == "ok" else f"::{level} title=PR size::{message}")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as out:
            table = "\n".join(["```", *rows, "```"])
            out.write(f"### PR size\n\n{head_line}\n\n{message}\n\n{table}\n")
    return 1 if level == "error" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
