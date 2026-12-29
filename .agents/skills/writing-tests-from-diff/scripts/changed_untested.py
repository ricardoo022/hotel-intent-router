"""List functions added or changed vs a base branch that no test file mentions.

Usage: changed_untested.py [--base main] [--root .]

Looks at src/hotel_router/ and scripts/ (tracked changes and new untracked files).
A function counts as tested when its name appears as a word in any tests/*.py.
That is a cheap hint, not proof: a test that names the function may still not bite
(use bite_check.py for that). Prints "path: function" per line.
Exit code: 0 = every changed function is mentioned by a test, 1 = some are not.
"""

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

DIRS = ("src/hotel_router", "scripts")


def git(root, *args):
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def changed_lines(root, base):
    """{path: set of changed line numbers in the new file}; None = whole file is new."""
    out = {}
    diff = git(root, "diff", "--merge-base", base, "-U0", "--", *DIRS)
    path = None
    for row in diff.splitlines():
        if row.startswith("+++ b/"):
            path = row[6:]
            out.setdefault(path, set())
        elif row.startswith("@@") and path:
            m = re.search(r"\+(\d+)(?:,(\d+))?", row)
            start, count = int(m.group(1)), int(m.group(2) or 1)
            out[path].update(range(start, start + count))
    for new in git(root, "ls-files", "--others", "--exclude-standard", "--", *DIRS).split():
        out[new] = None
    return out


def functions(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, set(range(node.lineno, node.end_lineno + 1))


def changed_untested(root, base="main"):
    root = Path(root)
    tests = "\n".join(p.read_text() for p in sorted((root / "tests").rglob("*.py")))
    found = []
    for path, lines in sorted(changed_lines(root, base).items()):
        if not path.endswith(".py") or not (root / path).exists():
            continue
        for name, span in functions((root / path).read_text()):
            touched = lines is None or span & lines
            if touched and not re.search(rf"\b{re.escape(name)}\b", tests):
                found.append((path, name))
    return found


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="main")
    ap.add_argument("--root", default=".")
    args = ap.parse_args(argv)
    found = changed_untested(args.root, args.base)
    for path, name in found:
        print(f"{path}: {name}")
    if not found:
        print("every changed function is mentioned by a test")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
