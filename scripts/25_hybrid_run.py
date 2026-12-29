"""Run the four setups on the frozen 250 messages, or check the run is ready (M7 X2).

--check  preflight only: hashes, constants and a warm-up of the real service. No paid call.
--run    PAID: sends messages to OpenRouter. Needs Ricardo's yes and OPENROUTER_API_KEY.
         Resumable: run it again and it continues from the saved records file.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from hotel_router.hybrid_run import SETUPS, Refused, load_frozen, preflight, run, settings_for
from hotel_router.router_actions import load_prompt
from hotel_router.router_clients import HttpModelClient, OpenRouterLlm
from hotel_router.router_graph import Router
from hotel_router.router_replay import load_saved_model

ROOT = Path(__file__).resolve().parent.parent
SAVED_VAL = "results/distilbert_varied_predictions_val_scaled.csv"


def read_key(environ) -> str:
    key = environ.get("OPENROUTER_API_KEY", "").strip()
    if not key or any(c.isspace() or not c.isprintable() for c in key):
        raise Refused("OPENROUTER_API_KEY is missing, or has whitespace or odd characters")
    return key


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true", help="PAID: needs Ricardo's yes")
    parser.add_argument("--service-url", default="http://127.0.0.1:8000")
    parser.add_argument("--records", default="results/m7_hybrid_records.csv")
    parser.add_argument("--messages", default=None)
    parser.add_argument("--onnx", default="models/onnx/distilbert_varied_seed42.onnx")
    args = parser.parse_args(argv)

    try:
        key = read_key(os.environ) if args.run else None
        frozen = load_frozen()
        messages_path = ROOT / (args.messages or frozen["messages_path"])
        model = HttpModelClient(args.service_url, timeout=frozen["model_timeout_s"])
        saved, prompt = load_saved_model(ROOT / SAVED_VAL), ROOT / frozen["prompt_path"]
        preflight(frozen, messages_path, prompt, ROOT / args.onnx, model, saved)
        if args.check:
            print("preflight OK", *(f"{k}: {v}" for k, v in frozen.items()), sep="\n")
            return 0
        messages = pd.read_csv(messages_path, dtype=str, keep_default_na=False)
        routers = {
            setup: Router(
                settings_for(setup, frozen),
                model_client=None if setup == "llm_only" else model,
                llm_client=OpenRouterLlm(
                    key,
                    timeout=frozen["llm_timeout_s"],
                    max_tries=frozen["llm_max_tries"],
                    prompt=load_prompt(prompt),
                )
                if setup in ("llm_only", "hybrid")
                else None,
            )
            for setup in SETUPS
        }
        stop = run(messages, routers, ROOT / args.records)
    except Refused as error:
        print(error, file=sys.stderr)
        return 1
    print(stop or "run complete")
    return 2 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
