"""Score the hybrid at each cut-off on validation, pick one and save it (M7 X1)."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from hotel_router.cutoff import (
    CANDIDATES,
    MAX_SENT,
    MIN_RIGHT,
    OFF_LIST_SHARE,
    choose,
    join,
    table_row,
)
from hotel_router.llm_backup import load_answers

ROOT = Path(__file__).resolve().parent.parent
MODEL = "results/distilbert_varied_predictions_val_scaled.csv"
ANSWERS = "results/m7_llm_backup_val.csv"
OUT = "results/m7_cutoff.json"
RULE = "The highest candidate with at least 219 of 230 in-list right and at most 76 of 230 sent."


def _shown(path: Path) -> str:
    """Relative to the repo root when inside it, else as given."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def build(model_path: Path, answers_path: Path) -> dict:
    model = pd.read_csv(model_path, dtype=str, keep_default_na=False)
    answers = load_answers(answers_path)
    joined = join(model, answers)
    rows = [table_row(joined, c) for c in CANDIDATES]
    in_list = joined["gold"] != ""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    return {
        "candidates": list(CANDIDATES),
        "limits": {"min_in_list_right": MIN_RIGHT, "max_sent_in_list": MAX_SENT},
        "rule": RULE,
        "chosen": choose(rows),
        "in_list": int(in_list.sum()),
        "off_list": int((~in_list).sum()),
        "llm_alone_in_list_right": int(
            (in_list & (joined["llm_predicted"] == joined["gold"])).sum()
        ),
        "off_list_share_for_cost": OFF_LIST_SHARE,
        "sources": {
            "model": {"path": _shown(model_path), "sha256": sha(model_path)},
            "answers": {"path": _shown(answers_path), "sha256": sha(answers_path)},
        },
        "rows": rows,
    }


def _same_content(saved_text: str, result: dict) -> bool:
    """Equal JSON apart from the two source paths: content hashes still have to match."""
    try:
        saved = json.loads(saved_text)
    except json.JSONDecodeError:
        return False
    fresh = json.loads(json.dumps(result))
    for value in (saved, fresh):
        sources = value.get("sources") if isinstance(value, dict) else None
        if isinstance(sources, dict):
            for source in sources.values():
                if isinstance(source, dict):
                    source.pop("path", None)
    return saved == fresh


def show(result: dict) -> None:
    n, off = result["in_list"], result["off_list"]
    for r in result["rows"]:
        lo, hi = r["in_list_ci95"]
        print(
            f"cutoff {r['cutoff']:.2f}: right {r['in_list_right']} of {n} ({lo:.4f}-{hi:.4f}), "
            f"gap {r['gap_points']} points, sent {r['sent_in_list']} of {n}, "
            f"off-list caught {r['off_list_caught']} of {off}, "
            f"cost per 1,000 {r['cost_per_1000_usd']} USD, meets {r['meets']}"
        )
    print(f"LLM alone: {result['llm_alone_in_list_right']} of {n} in-list right")
    print(f"chosen: {result['chosen']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check", action="store_true", help="compare with the saved file, write nothing"
    )
    ap.add_argument("--model", default=str(ROOT / MODEL))
    ap.add_argument("--answers", default=str(ROOT / ANSWERS))
    ap.add_argument("--out", default=str(ROOT / OUT))
    args = ap.parse_args(argv)
    result = build(Path(args.model), Path(args.answers))
    show(result)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    out = Path(args.out)
    if args.check:
        same = out.exists() and _same_content(out.read_text(), result)
        print(f"check: {'same as' if same else 'DIFFERENT from'} {args.out}")
        return 0 if same and result["chosen"] is not None else 1
    out.write_text(text)
    print(f"written: {args.out}")
    return 0 if result["chosen"] is not None else 1


if __name__ == "__main__":
    sys.exit(main())
