"""Blind label check of the kept written rows (plan M3 B2).

`sample` writes 50 rows as id,text (no intent) for a checker who has only the
labelling guide's intent section. `score` compares the checker's id,intent file
with the writer's intents, keeps those labels (blind_check_labels.csv) and writes
blind_check.json. Prints counts only, never message text.

Usage: uv run python scripts/09_blind_check.py sample --out FILE
       uv run python scripts/09_blind_check.py score --labels FILE --checker NAME
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from hotel_router.varied import blind_sample, load_written, score_blind_check

ROOT = Path(__file__).resolve().parent.parent


def sample(a: argparse.Namespace) -> None:
    blind = blind_sample(load_written(a.varied))[["id", "text"]]
    if a.out.exists():
        raise ValueError(f"{a.out}: already exists, not overwritten")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    blind.to_csv(a.out, index=False, lineterminator="\n", encoding="utf-8")
    print(f"wrote {len(blind)} rows (id,text) to {a.out}")


def score(a: argparse.Namespace) -> None:
    drawn = blind_sample(load_written(a.varied))
    labels = pd.read_csv(a.labels, dtype=str, keep_default_na=False)
    result = score_blind_check(drawn, labels)  # refuses bad labels before anything is written
    kept = labels.assign(id=labels["id"].astype(int)).sort_values("id")[["id", "intent"]]
    a.labels_out.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(a.labels_out, index=False, lineterminator="\n", encoding="utf-8")
    record = {
        "file_sha256": hashlib.sha256(a.varied.read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(a.labels_out.read_bytes()).hexdigest(),
        "checker": a.checker,
        **result,
    }
    a.record.parent.mkdir(parents=True, exist_ok=True)
    a.record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"agree: {record['agree']}/{record['sample_size']}")
    print(f"disagreements: {len(record['disagreements'])}")
    print(f"wrote {a.labels_out}")
    print(f"wrote {a.record}")


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = args.add_subparsers(required=True)
    sample_args = commands.add_parser("sample", help="write the blind id,text file")
    sample_args.add_argument("--out", type=Path, required=True)
    sample_args.set_defaults(command=sample)
    score_args = commands.add_parser("score", help="compare the checker's labels")
    score_args.add_argument("--labels", type=Path, required=True)
    score_args.add_argument("--record", type=Path, default=ROOT / "data/varied/blind_check.json")
    score_args.add_argument("--checker", required=True, help="who labelled, e.g. the model")
    score_args.add_argument(
        "--labels-out", type=Path, default=ROOT / "data/varied/blind_check_labels.csv"
    )
    score_args.set_defaults(command=score)
    for command in (sample_args, score_args):
        command.add_argument(
            "--varied", type=Path, default=ROOT / "data/processed/varied_train.csv"
        )
    a = args.parse_args()
    try:
        a.command(a)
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
