"""Print the results table and PR status for a PR's Evidence section.

Usage:
  approval_card.py --model NAME=BEFORE.csv,AFTER.csv [--control NAME=FILE.csv ...]
                   [--fresh NAME=FILE.csv ...] [--pr NUMBER] [--gold synthetic_val.csv]

--model    saved predictions before and after the change (repeat per model)
--control  predictions from a run that must NOT reach the real result, e.g. shuffled labels
--fresh    a second file you made by running the model again; the table says it is
           identical only if the bytes match (a copy would match too: it can't tell)
--pr       add the PR's head commit, check results and commits behind its base (uses gh)

Counts in-list synthetic validation messages (a gold intent is set). Prints numbers only,
never message text. Same inputs give the same table. It checks saved files: it does not
prove that a model made them.

Exit 0: ok. Exit 1: a control reached the real result, or a fresh file differs.
Exit 2: bad input (missing or repeated messages, or a test set file).
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

SET = "synthetic_val"
RESAMPLES = 10_000
SEED = 42


class BadInput(Exception):
    pass


def read(path: str) -> list[dict]:
    if "test" in Path(path).name:
        raise BadInput(f"{path}: looks like a test set file, which is never read here")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any("test" in r.get("set", "") for r in rows):
        raise BadInput(f"{path}: holds test set rows, which are never read here")
    return rows


def correct(path: str, gold: dict[str, str]) -> list[bool]:
    """Right or wrong per gold message, in a fixed order."""
    seen: dict[str, str] = {}
    for r in read(path):
        if r.get("set", SET) == SET and r["text"] in gold:
            if r["text"] in seen:
                raise BadInput(f"{path}: a message appears twice")
            seen[r["text"]] = r["predicted"]
    if len(seen) != len(gold):
        raise BadInput(f"{path}: has {len(seen)} of {len(gold)} in-list messages")
    return [seen[t] == gold[t] for t in sorted(gold)]


# No zip(strict=True): the skill runs this with the system python3 (3.9 on macOS).
def interval(before: list[bool], after: list[bool]) -> str:
    """95% bootstrap range of the gain, in percentage points."""
    diff = [int(a) - int(b) for b, a in zip(before, after)]  # noqa: B905
    rng = random.Random(SEED)
    gains = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(RESAMPLES))
    low, high = gains[int(0.025 * RESAMPLES)], gains[int(0.975 * RESAMPLES) - 1]
    return f"{100 * low:.1f} to {100 * high:.1f}"


def pairs(values: list[str]) -> list[tuple[str, str]]:
    out = []
    for v in values:
        name, sep, path = v.partition("=")
        if not sep or not name or not path:
            raise BadInput(f"expected NAME=FILE, got {v!r}")
        out.append((name, path))
    return out


def table(a: argparse.Namespace) -> tuple[str, bool]:
    gold = {r["text"]: r["intent"] for r in read(a.gold) if r["intent"]}
    models = pairs(a.model)
    controls, fresh = pairs(a.control), dict(pairs(a.fresh))
    unknown = ({n for n, _ in controls} | set(fresh)) - {n for n, _ in models}
    if unknown:
        raise BadInput(f"no --model named {', '.join(sorted(unknown))}")

    lines = [
        f"| Model (right of {len(gold)}) | Before | After | Fixed / broke "
        "| Gain, 95% range (points) | Controls | Rerun? |",
        "|---|---|---|---|---|---|---|",
    ]
    ok = True
    for name, files in models:
        before_path, sep, after_path = files.partition(",")
        if not sep:
            raise BadInput(f"--model {name} needs BEFORE.csv,AFTER.csv")
        before, after = correct(before_path, gold), correct(after_path, gold)
        fixed = sum(a_ and not b for b, a_ in zip(before, after))  # noqa: B905
        broke = sum(b and not a_ for b, a_ in zip(before, after))  # noqa: B905

        scores = [sum(correct(path, gold)) for n, path in controls if n == name]
        control = "not run"
        if scores:
            reached = sum(s >= sum(after) for s in scores)
            control = f"{reached} of {len(scores)} reached {sum(after)} (best {max(scores)})"
            if reached:
                control, ok = f"FAIL: {control}", False

        rerun = "recounted only, model not rerun"
        if name in fresh:
            if os.path.samefile(fresh[name], after_path):
                raise BadInput(f"--fresh {name} is the same file as AFTER")
            if Path(fresh[name]).read_bytes() == Path(after_path).read_bytes():
                rerun = "fresh file given, identical"
            else:
                rerun, ok = "RERUN DIFFERS", False

        lines.append(
            f"| {name} | {sum(before)}/{len(gold)} | {sum(after)}/{len(gold)} "
            f"| +{fixed} / -{broke} | {interval(before, after)} | {control} | {rerun} |"
        )
    return "\n".join(lines), ok


def gh(*args: str) -> str:
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if r.returncode:
        raise BadInput(f"gh failed: {r.stderr.strip()}")
    return r.stdout


def status(number: str) -> str:
    fields = "headRefOid,baseRefName,statusCheckRollup"
    pr = json.loads(gh("pr", "view", number, "--json", fields))
    checks = ", ".join(
        f"{c.get('name') or c.get('context')} "
        f"{(c.get('conclusion') or c.get('state') or 'PENDING').lower()}"
        for c in pr["statusCheckRollup"]
    )
    compare = f"repos/{{owner}}/{{repo}}/compare/{pr['baseRefName']}...{pr['headRefOid']}"
    behind = gh("api", compare, "--jq", ".behind_by").strip()
    return (
        f"Status at `{pr['headRefOid'][:7]}`: checks: {checks or 'none'}; "
        f"{behind} commits behind `{pr['baseRefName']}`."
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", action="append", default=[], metavar="NAME=BEFORE,AFTER")
    p.add_argument("--control", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--fresh", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--gold", default="data/processed/synthetic_val.csv")
    p.add_argument("--pr", help="PR number, for the status line")
    a = p.parse_args()
    if not a.model and not a.pr:
        p.error("give --model, --pr or both")
    try:
        text, ok = table(a) if a.model else ("", True)
        line = status(a.pr) if a.pr else ""
    except (BadInput, OSError, KeyError) as e:
        print(f"bad input: {e}", file=sys.stderr)
        return 2
    print("\n\n".join(x for x in (text, line) if x))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
