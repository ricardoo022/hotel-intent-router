"""Ask the LLM about the 280 validation messages once, then score them (M7 E1)."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import pandas as pd

from hotel_router.llm_backup import (
    FINAL,
    Refused,
    check_answers,
    count_answers,
    finished,
    load_answers,
    run,
)
from hotel_router.router_actions import NONE_ANSWER, load_prompt
from hotel_router.router_clients import OpenRouterLlm, _m3
from hotel_router.synthetic import load_synthetic

ROOT = Path(__file__).resolve().parent.parent
MESSAGES = "data/processed/synthetic_val.csv"
M3_ANSWERS = "results/llm_predictions_val.csv"
OUT = "results/m7_llm_backup_val.csv"


def _ci(ci) -> str:
    return "none" if ci is None else f"{ci[0]:.4f} to {ci[1]:.4f}"


def _final(frame) -> int:
    return int(frame["status"].isin(FINAL).sum())


def _report(frame) -> str:
    cost = frame["cost_usd"].dropna()
    money = f"${cost.sum():.6f}" if len(cost) else "missing"
    tries, missing = int(frame["tries"].sum()), int(frame["tries_without_cost"].sum())
    return f"reported cost: {money}; tries: {tries}; tries without a reported cost: {missing}"


def score(saved, sha: str, model: str) -> None:
    """Print the score beside saved M3 answers; wrong messages by id and label only."""
    c = count_answers(saved)
    m3 = count_answers(pd.read_csv(ROOT / M3_ANSWERS, dtype=str, keep_default_na=False))
    right = f"{c['in_list_right']} of {c['in_list']} ({_ci(c['in_list_ci95'])})"
    m3_right = f"{m3['in_list_right']} of {m3['in_list']} ({_ci(m3['in_list_ci95'])})"
    print(f"in-list right: {right}; M3 saved: {m3_right}")
    print(f"in-list called none: {c['in_list_called_none']}")
    print(f"off-list caught: {c['off_list_caught']} of {c['off_list']} ({_ci(c['off_list_ci95'])})")
    print(f"invalid answers: {c['invalid_in_list']} in-list, {c['invalid_off_list']} off-list")
    print(f"total {_report(saved)}")
    print(f"mean seconds: {saved['seconds'].mean():.3f}; model: {model}; prompt sha256: {sha}")
    wrong = saved[saved["predicted"] != saved["gold"].where(saved["gold"] != "", NONE_ANSWER)]
    print(f"wrong messages: {len(wrong)}")
    for row in wrong.itertuples():
        print(f"  id {row.id}: gold {row.gold or 'off-list'}, answer {row.predicted or 'invalid'}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--paid", action="store_true", help="real calls; needs OPENROUTER_API_KEY")
    flags.add_argument("--score-only", action="store_true", help="print the score; no calls")
    parser.add_argument("--max-usd", type=float, default=0.50)
    parser.add_argument("--max-tries", type=int, default=330)
    parser.add_argument("--out", type=Path, default=ROOT / OUT)
    args = parser.parse_args(argv)

    messages = load_synthetic(ROOT / MESSAGES)
    prompt_sha = hashlib.sha256(load_prompt().encode("utf-8")).hexdigest()
    model = _m3().MODEL
    try:
        saved = load_answers(args.out)
        check_answers(saved, messages, prompt_sha, model)
        if args.score_only:
            if not finished(saved, messages):
                print(f"not finished: {_final(saved)} of {len(messages)} final, {len(saved)} saved")
                return 1
            score(saved, prompt_sha, model)
            return 0
        if not args.paid:
            left = len(messages) - _final(saved)
            print(f"calls left: {left} of {len(messages)}; model {model}; prompt {prompt_sha}")
            print(f"caps: max_usd {args.max_usd}, max_tries {args.max_tries}")
            print("No call was made")
            return 0
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key or any(c.isspace() or not c.isprintable() for c in key):
            print("OPENROUTER_API_KEY is not set or has whitespace or odd characters; no call")
            return 1
        reason = run(
            messages,
            OpenRouterLlm(key),
            args.out,
            prompt_sha256=prompt_sha,
            model=model,
            max_usd=args.max_usd,
            max_tries=args.max_tries,
        )
    except Refused as error:
        print(error)
        return 1
    saved = load_answers(args.out)
    if reason:
        print(reason)
    print(f"{_final(saved)} of {len(messages)} rows final; {_report(saved)}")
    if not reason:
        return 0
    print(
        "Saved answers are kept. Run the same command again to go on; "
        "if a cap stopped it, raise that cap."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
