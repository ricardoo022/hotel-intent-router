"""Replay E1's saved answers through the M7 app and check X1's table: no LLM call, no cost.

Without --service-url the model's answers come from the saved validation file. With it, the
real M5 service is asked for every message, and the saved file is used only for the expected
path of the hybrid (`HYBRID_CUTOFF`, frozen by X1)."""

import argparse
import json
import sys
from pathlib import Path

from hotel_router.cutoff import Refused
from hotel_router.router_clients import HttpModelClient
from hotel_router.router_graph import HYBRID_CUTOFF
from hotel_router.router_replay import (
    load_e1,
    load_saved_model,
    replay_hybrid,
    replay_llm_only,
    replay_model_only,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_CSV = "results/distilbert_varied_predictions_val_scaled.csv"
E1_CSV = "results/m7_llm_backup_val.csv"
X1_JSON = "results/m7_cutoff.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--service-url", default=None)
    args = parser.parse_args(argv)

    try:
        model = load_saved_model(args.root / MODEL_CSV)
        e1 = load_e1(args.root / E1_CSV, model)
        x1 = json.loads((args.root / X1_JSON).read_text())
        client = None if args.service_url is None else HttpModelClient(args.service_url)
        label = (
            "saved file, the service was not asked"
            if client is None
            else f"live from {args.service_url}"
        )
        print(f"model answers: {label}")
        m = replay_model_only(model, client=client)
        ll = replay_llm_only(e1)
        h = replay_hybrid(model, e1, HYBRID_CUTOFF, client=client)
    except Refused as error:
        print(error)
        return 1

    row = next((r for r in x1["rows"] if abs(r["cutoff"] - round(HYBRID_CUTOFF, 2)) < 1e-9), None)
    print(f"model only: {m['same']} of {m['rows']} give the saved model intent")
    print(f"LLM only: {ll['same']} of {ll['rows']} end where E1's saved answer says")
    print(f"hybrid at {HYBRID_CUTOFF}: {h['same']} of {h['rows']} take the path of X1's table")
    table = (
        (row["in_list_right"], row["sent_in_list"], row["off_list_sent"], row["off_list_caught"])
        if row is not None
        else None
    )
    print(
        "hybrid totals against X1's row: "
        f"in-list right {h['in_list_right']} ({table[0] if table else 'no row'}), "
        f"in-list sent {h['sent_in_list']} ({table[1] if table else 'no row'}), "
        f"off-list sent {h['off_list_sent']} ({table[2] if table else 'no row'}), "
        f"off-list caught {h['off_list_caught']} ({table[3] if table else 'no row'})"
    )
    print("saved LLM answers only: no LLM call, no cost")

    failed = []
    if m["same"] != 280 or m["rows"] != 280:
        failed.append(f"model only {m['same']} of {m['rows']}, need 280 of 280")
    if ll["same"] != 280 or ll["rows"] != 280:
        failed.append(f"LLM only {ll['same']} of {ll['rows']}, need 280 of 280")
    if h["same"] != 280 or h["rows"] != 280:
        failed.append(f"hybrid path {h['same']} of {h['rows']}, need 280 of 280")
    got = (h["in_list_right"], h["sent_in_list"], h["off_list_sent"], h["off_list_caught"])
    if table is None:
        failed.append(f"X1's table has no row at cut-off {HYBRID_CUTOFF}")
    elif got != table:
        failed.append(f"hybrid totals {got} differ from X1's row {table}")
    if x1.get("chosen") != HYBRID_CUTOFF:
        failed.append(
            f"X1's chosen cut-off is {x1.get('chosen')}, not HYBRID_CUTOFF {HYBRID_CUTOFF}"
        )
    for line in failed:
        print(f"MISMATCH: {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
