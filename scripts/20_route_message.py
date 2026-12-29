"""Send one guest message through the M7 router: one mode, or all three side by side (B3).

The model is the M5 service (POST /predict, default http://127.0.0.1:8000).
The LLM is chosen on purpose, so nothing is paid by accident:
  --live-llm            google/gemini-3.8-flash on OpenRouter, PAID, needs OPENROUTER_API_KEY
Without --live-llm, an LLM mode replays E1's real saved answer when the message is one of the
280 validation messages; any other message stops and says a live LLM is needed.

Usage: uv run python scripts/20_route_message.py "Can we check in at 10am?" --mode all --live-llm
"""

import argparse
import os
import sys
from pathlib import Path

from hotel_router.router_clients import HttpModelClient, OpenRouterLlm
from hotel_router.router_graph import HYBRID_CUTOFF, MODES, Router, RouterSettings
from hotel_router.router_replay import SavedLlm, load_e1, load_saved_model

ROOT = Path(__file__).resolve().parent.parent
MODEL_CSV = "results/distilbert_varied_predictions_val_scaled.csv"
E1_CSV = "results/m7_llm_backup_val.csv"
COLUMNS = ("mode", "ended at", "path", "confidence", "LLM cost", "time")


def table(rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(row[i]) for row in [COLUMNS, *rows]) for i in range(len(COLUMNS))]
    lines = [COLUMNS, *rows]
    return "\n".join(
        "  ".join(cell.ljust(w) for cell, w in zip(r, widths, strict=True)) for r in lines
    )


def cost_cell(cost: float | None) -> str:
    return "missing" if cost is None else f"${cost:.6f}"


def row(record: dict) -> tuple[str, ...]:
    confidence = record["model_confidence"]
    return (
        record["mode"],
        record["ended_at"],
        " -> ".join(record["path"]),
        "-" if confidence is None else f"{confidence:.4f}",
        cost_cell(record["llm_cost_usd"]),
        f"{record['seconds'] * 1000:.1f} ms",
    )


def saved_llm(message: str):
    """The real E1 saved answer for this message, or None when it is not one of the 280."""
    model = load_saved_model(ROOT / MODEL_CSV)
    e1 = load_e1(ROOT / E1_CSV, model)
    rows = e1[e1["text"] == message]
    if rows.empty:
        return None
    banner = (
        "SAVED LLM: replayed E1's saved answer from results/m7_llm_backup_val.csv; "
        "no call was made now, and the cost shown is E1's recorded cost."
    )
    return SavedLlm(rows), banner


def build_llm(args, environ, message: str):
    """(client, banner) or (None, message-and-exit-code)."""
    if args.live_llm:
        key = environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            return None, ("OPENROUTER_API_KEY is not set; no call was made", 1)
        if any(c.isspace() or not c.isprintable() for c in key):
            return None, ("OPENROUTER_API_KEY has whitespace or odd characters; no call", 1)
        client = OpenRouterLlm(key)
        return client, f"LIVE LLM: {client!r} on OpenRouter (paid)."
    try:
        replay = saved_llm(message)
    except (OSError, ValueError) as error:
        return None, (
            f"Saved E1 answers could not be read: {error}; pass --live-llm for a live call. "
            "No call was made.",
            1,
        )
    if replay is not None:
        return replay
    return None, (
        "An LLM mode needs a live LLM: pass --live-llm (paid, needs OPENROUTER_API_KEY). "
        "The message is not one of E1's 280 saved validation messages to replay.",
        2,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("message")
    parser.add_argument("--mode", choices=[*MODES, "all"], default="all")
    parser.add_argument("--service-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cutoff", type=float, default=HYBRID_CUTOFF)
    parser.add_argument(
        "--threshold", type=float, default=None, help="model only: below -> reception"
    )
    parser.add_argument("--max-llm-tries", type=int, default=None)
    parser.add_argument("--live-llm", action="store_true", help="PAID: needs OPENROUTER_API_KEY")
    args = parser.parse_args(argv)

    modes = list(MODES) if args.mode == "all" else [args.mode]
    llm, banner = None, None
    if any(m != "model_only" for m in modes):
        llm, banner = build_llm(args, os.environ, args.message)
        if llm is None:
            print(banner[0])
            return banner[1]
    model = HttpModelClient(args.service_url)

    records = []
    for mode in modes:
        settings = RouterSettings(
            mode=mode,
            cutoff=args.cutoff,
            threshold=args.threshold,
            max_llm_tries=args.max_llm_tries,
        )
        records.append(Router(settings, model_client=model, llm_client=llm).route(args.message))

    if banner:
        print(banner)
    if "hybrid" in modes:
        if args.cutoff == HYBRID_CUTOFF:
            print(f"hybrid cut-off {args.cutoff} (frozen by M7 X1)")
        else:
            print(f"hybrid cut-off {args.cutoff} (set by hand, not X1's)")
    print(table([row(r) for r in records]))
    for r in records:
        if r["reception_reason"]:
            print(f"{r['mode']}: reception because {r['reception_reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
