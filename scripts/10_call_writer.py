"""Send the writer brief to the writer model, one paid call (plan M3 B2).

Writes written.csv and writer_meta.json, and refuses to run if either exists.
With --top-up and --count it asks the first call's model for more rows of one
intent and appends them. Prints the served model, token usage, cost and row
count, never the key or message text.

Usage: uv run python scripts/10_call_writer.py [--top-up INTENT --count N]
"""

import argparse
import csv
import sys
from pathlib import Path

from hotel_router.writer import MODEL, call_writer, read_key, top_up_writer

ROOT = Path(__file__).resolve().parent.parent


def _data_rows(path: Path) -> int:
    with open(path, newline="", encoding="utf-8") as f:
        return max(sum(1 for row in csv.reader(f) if row) - 1, 0)


def run(a: argparse.Namespace) -> None:
    top_up = a.top_up is not None
    if top_up != (a.count is not None):
        raise ValueError("--top-up and --count go together; no call was made")
    if top_up and a.model is not None:
        raise ValueError("--model: a top-up uses the first call's model; no call was made")
    if top_up:
        meta = top_up_writer(a.brief, read_key(a.env), a.out_dir, a.top_up, a.count)
        call = meta["additions"][-1]
    else:
        model = MODEL if a.model is None else a.model
        call = meta = call_writer(a.brief, read_key(a.env), a.out_dir, model=model)
    usage = call["usage"] or {}
    print(f"served model: {call['version']}")
    print(
        "tokens: "
        + ", ".join(
            f"{name} {usage.get(f'{name}_tokens', 'unknown')}"
            for name in ("prompt", "completion", "total")
        )
    )
    if "cost" in usage:
        print(f"cost: {usage['cost']}")
    written = a.out_dir / "written.csv"
    if top_up:
        print(f"rows added: {call['rows_received']}")
    print(f"data rows: {_data_rows(written)}")
    print(f"wrote {written}")
    print(f"wrote {a.out_dir / 'writer_meta.json'}")


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--brief", type=Path, default=ROOT / "data/varied/writer_brief.txt")
    args.add_argument("--env", type=Path, default=ROOT / ".env")
    args.add_argument("--out-dir", type=Path, default=ROOT / "data/varied")
    args.add_argument("--model", help=f"first call only (default {MODEL})")
    args.add_argument("--top-up", metavar="INTENT", help="append more rows of this intent")
    args.add_argument("--count", type=int, help="how many rows --top-up asks for")
    try:
        run(args.parse_args())
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    except Exception as e:
        # No traceback: it could quote the key or a message.
        print(f"unexpected error: {type(e).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
