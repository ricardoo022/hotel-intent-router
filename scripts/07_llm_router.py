"""LLM router: label the in-list synthetic val messages with one prompt (plan M3, E1).

One call per message to OpenRouter. Writes llm_predictions_val.csv and llm_val_meta.json,
with the cost and response time of each call. Refuses to run if the predictions file exists.
--score-only rebuilds the metrics from the CSV and makes no calls.

Usage: uv run --env-file .env python scripts/07_llm_router.py     (paid)
       uv run python scripts/07_llm_router.py --score-only
"""

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError
from sklearn.metrics import accuracy_score

from hotel_router.bitext import SEED
from hotel_router.compare import RESAMPLES, band, bootstrap_macro_f1_ci
from hotel_router.labels import INTENTS
from hotel_router.synthetic import load_synthetic

ROOT = Path(__file__).resolve().parent.parent

MODEL = "google/gemini-3.8-flash"
TEMPERATURE = 0
URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT_SECONDS = 60
MAX_TRIES = 5
COLUMNS = ("text", "gold", "predicted", "confidence", "set", "cost_usd", "response_seconds")
PREDICTIONS_FILE = "llm_predictions_val.csv"
META_FILE = "llm_val_meta.json"

PROMPT = """\
You route a hotel guest's message to one action.

Rule: the label is what the guest wants the hotel to do or tell them right now. If two intents fit, use the "Not this" notes.

Intents:

Reservations
- book_hotel: find, look for or book a new hotel stay. Example: "Need a double room in Lisbon for 12–14 March". Not this: changing an existing booking is change_hotel_reservation.
- change_hotel_reservation: modify an existing booking (dates, room, details, or add nights, guests, children, beds or rooms). Examples: "Can I move my booking to next weekend?", "Can I add my sister to our booking?"
- cancel_hotel_reservation: cancel an existing booking. Example: "Please cancel my stay, my flight got cancelled". Not this: asking only what cancelling costs is cancellation_fees.
- check_hotel_reservation: see or confirm details of an existing booking. Example: "Can you confirm my booking under Silva?"
- cancellation_fees: ask about cancellation or early termination fees or policy. Example: "Is there a fee if I cancel 2 days before?" Not this: actually cancelling is cancel_hotel_reservation.

Prices and offers
- check_hotel_prices: ask regular room or hotel prices. Example: "How much is a double room per night?" Not this: deals, discounts and promotions are check_hotel_offers.
- check_hotel_offers: ask about deals, offers, promotions, packages. Example: "Any special offers for a weekend stay?" Not this: a plain price is check_hotel_prices.
- redeem_points: use loyalty or reward points. Example: "Can I pay part of the stay with my points?"

Arrival and departure
- check_in: check in, check-in information or times, early check-in. Example: "Can we check in at 10am?" Not this: storing bags before check-in is store_luggage.
- check_out: check out, check-out information or times, late check-out. Example: "Could we leave the room at 2pm instead of 12?" Not this: storing bags after check-out is store_luggage.
- store_luggage: leave or collect luggage before check-in or after check-out. Example: "Can we leave our bags at reception after checkout?"
- shuttle_service: book or ask about a transfer or shuttle (airport, station). Example: "Do you have a shuttle from the airport?" Not this: parking is book_parking_space.
- book_parking_space: book or ask about parking at the hotel. Example: "Is there parking for 2 cars?"
- bring_pets: bring pets, pet policy. Example: "Can we bring our small dog?"

Hotel services and information
- check_hotel_facilities: ask what facilities, amenities or services the hotel or room has. Examples: "Does the room have a kettle?", "Do you have a gym?"
- check_menu: see the hotel menu or what food is served. Example: "What's on the dinner menu tonight?"
- host_event: organise an event, party or meeting at the hotel. Example: "We'd like to host a 40-person birthday dinner"

Money after the stay
- invoices: get, see or download a bill or invoice. Example: "I need the invoice with my company VAT number"
- get_refund: get money back. Example: "Still waiting for the refund for my cancelled room"

Feedback and contact
- file_complaint: make a formal complaint about the hotel, room or staff. Example: "I want to file a complaint about how the staff treated us"
- leave_review: leave a review or opinion. Example: "Where can I leave a review? Loved the stay"
- customer_service: contact customer service or support (call, email, talk). Example: "What's your customer support email?" Not this: asking only for a person or a human is human_agent.
- human_agent: talk to a human, a person or an agent, often after the bot fails. Example: "I don't understand, let me talk to a real person" Not this: naming "customer service" is customer_service.

Answer with the one intent that fits the guest's message best."""  # noqa: E501

NOTES = (
    "Synthetic val messages and labels were written by Claude.",
    "The LLM got the label definitions that guided the synthetic sets.",
    "Response time includes the network and the provider, so it is not a like-for-like "
    "comparison with a model running on a local CPU.",
)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal[INTENTS]


class TechnicalError(Exception):
    """A failure worth another try."""


# --- one call ---


def request_body(text: str) -> dict:
    return {
        "model": MODEL,
        "temperature": TEMPERATURE,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": text},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": Answer.model_json_schema()},
        },
        "provider": {"require_parameters": True},
    }


def parse_answer(content) -> str:
    """The intent, or "" when the content does not fit `Answer`."""
    if not isinstance(content, str):
        return ""
    try:
        return Answer.model_validate_json(content).intent
    except ValidationError:
        return ""


def _error(message: str, code) -> Exception:
    if isinstance(code, str) and code.isdecimal():
        code = int(code)
    retry = code in (408, 429) or (isinstance(code, int) and 500 <= code < 600)
    return TechnicalError(message) if retry else RuntimeError(message)


def _try_once(request, opener) -> dict:
    start = time.perf_counter()
    try:
        with opener(request, timeout=TIMEOUT_SECONDS) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        raise _error(f"HTTP {error.code}", error.code) from error
    except (OSError, http.client.HTTPException) as error:  # timeout or connection
        raise TechnicalError(f"connection failed: {type(error).__name__}") from error
    seconds = time.perf_counter() - start

    try:
        body = json.loads(raw)
    except ValueError:  # cut off or broken
        raise TechnicalError("HTTP 200 with a body that is not JSON") from None
    if not isinstance(body, dict):
        raise RuntimeError("HTTP 200 with a body that is not an object")
    choices = body.get("choices") or []
    failed = body.get("error") or (choices[0].get("error") if choices else None)
    if failed:
        if not isinstance(failed, dict):
            raise RuntimeError("HTTP 200 with an error that is not an object")
        code = failed.get("code")
        raise _error(f"error {code} in an HTTP 200 answer", code)
    if not choices:
        raise RuntimeError("HTTP 200 without choices and without error")
    content = (choices[0].get("message") or {}).get("content")
    return {
        "predicted": parse_answer(content),
        "answer": content,
        "cost_usd": (body.get("usage") or {}).get("cost"),
        "response_seconds": round(seconds, 3),
        "served_model": body.get("model"),
        "provider": body.get("provider"),
    }


def call(text: str, api_key: str, opener=urllib.request.urlopen, sleep=time.sleep) -> dict:
    request = urllib.request.Request(
        URL,
        data=json.dumps(request_body(text)).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return _try_once(request, opener)
        except TechnicalError as error:
            if attempt == MAX_TRIES:
                raise RuntimeError(f"{MAX_TRIES} tries failed, last: {error}") from error
            sleep(2**attempt)


# --- the run ---


def in_list_rows(processed_dir) -> pd.DataFrame:
    df = load_synthetic(Path(processed_dir) / "synthetic_val.csv")
    in_list = df[df["intent"] != ""].rename(columns={"intent": "gold"})
    return in_list[["text", "gold"]].reset_index(drop=True)


def classify(rows: pd.DataFrame, api_key: str, caller=call) -> tuple[pd.DataFrame, list[dict]]:
    """One call per row, in order. The caller gets the text and the key, never the gold."""
    results = []
    for number, text in enumerate(rows["text"], start=1):
        try:
            results.append(caller(text, api_key))
        except (Exception, KeyboardInterrupt) as error:
            # another library's message can hold the request headers, so the key: type name only
            reason = str(error) if type(error) is RuntimeError else type(error).__name__
            cost = sum(r["cost_usd"] for r in results if r["cost_usd"] is not None)
            raise RuntimeError(
                f"call {number} of {len(rows)} failed ({reason}). {len(results)} answer(s) "
                f"received, reported cost {round(cost, 6)} USD; nothing was written."
            ) from None
        if number % 25 == 0:
            print(f"{number} of {len(rows)} calls done")
    predictions = pd.DataFrame(
        {
            "text": rows["text"].to_list(),
            "gold": rows["gold"].to_list(),
            "predicted": [r["predicted"] for r in results],
            "confidence": "",
            "set": "synthetic_val",
            "cost_usd": pd.array([r["cost_usd"] for r in results], dtype="Float64"),
            "response_seconds": [r["response_seconds"] for r in results],
        }
    )
    return predictions[list(COLUMNS)], results


def read_predictions(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["cost_usd"] = pd.array([float(v) if v else None for v in df["cost_usd"]], dtype="Float64")
    df["response_seconds"] = df["response_seconds"].astype(float)
    return df


# --- scores ---


def score(predictions: pd.DataFrame, distilbert: dict) -> dict:
    """The gap is LLM macro-F1 minus DistilBERT's, in points (plan.md, M3 done-when)."""
    gold, predicted = predictions["gold"].to_list(), predictions["predicted"].to_list()
    llm = bootstrap_macro_f1_ci(gold, predicted)
    gap = round((llm["macro_f1"] - distilbert["macro_f1"]) * 100, 2)
    cost = predictions["cost_usd"].dropna().to_numpy(dtype=float)
    seconds = predictions["response_seconds"].to_numpy(dtype=float)
    return {
        "rows": len(predictions),
        "accuracy": round(float(accuracy_score(gold, predicted)), 4),
        "macro_f1": llm["macro_f1"],
        "ci95": llm["ci95"],
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED},
        "invalid": predicted.count(""),
        "cost_usd": {
            "total": round(float(cost.sum()), 6) if len(cost) else None,
            "average": round(float(cost.mean()), 8) if len(cost) else None,
            "rows_with_cost": len(cost),
            "rows_without_cost": len(predictions) - len(cost),
        },
        "response_seconds": {
            "median": round(float(np.median(seconds)), 3),
            "p95": round(float(np.percentile(seconds, 95)), 3),
        },
        "gap_to_distilbert": {
            "llm": llm,
            "distilbert_seed42": {
                "macro_f1": distilbert["macro_f1"],
                "ci95": distilbert["ci95"],
            },
            "gap_points": gap,
            "band": band(gap),
        },
    }


def distilbert_score(results_dir) -> dict:
    path = Path(results_dir) / "distilbert_metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))["vs_baseline"]["distilbert"]


def _write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(processed_dir, results_dir, out_dir, api_key: str, caller=call) -> dict:
    out_dir = Path(out_dir)
    path = out_dir / PREDICTIONS_FILE
    if path.exists():
        raise RuntimeError(f"{path} already exists: no second paid run (use --score-only)")
    rows = in_list_rows(processed_dir)
    distilbert_score(results_dir)  # fail before paying, not after
    predictions, results = classify(rows, api_key, caller)

    out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False, encoding="utf-8")
    meta = {
        "model": MODEL,
        "temperature": TEMPERATURE,
        "prompt": PROMPT,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "served_models": sorted({r["served_model"] for r in results if r["served_model"]}),
        "providers": sorted({r["provider"] for r in results if r["provider"]}),
        "invalid_answers": [
            {"row": row, "answer": None if r["answer"] is None else str(r["answer"])}
            for row, r in enumerate(results)
            if not r["predicted"]
        ],
        "notes": list(NOTES),
    }
    _write_json(meta, out_dir / META_FILE)  # before scoring: a bug there costs no second run
    return score_only(results_dir, out_dir)


def score_only(results_dir, out_dir) -> dict:
    meta_path = Path(out_dir) / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    predictions = read_predictions(Path(out_dir) / PREDICTIONS_FILE)
    meta["metrics"] = score(predictions, distilbert_score(results_dir))
    _write_json(meta, meta_path)
    return meta


def summary(meta: dict) -> str:
    m = meta["metrics"]
    gap, cost, seconds = m["gap_to_distilbert"], m["cost_usd"], m["response_seconds"]
    distilbert = gap["distilbert_seed42"]
    zero_width = (
        ["Every row is right, so the bootstrap interval has zero width; it is not certainty."]
        if m["accuracy"] == 1.0
        else []
    )
    return "\n".join(
        [
            f"model {meta['model']} | temperature {meta['temperature']} | date {meta['date']}",
            f"rows {m['rows']} | invalid answers {m['invalid']}",
            f"accuracy {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | 95% CI {m['ci95']}",
            *zero_width,
            f"DistilBERT seed 42: macro-F1 {distilbert['macro_f1']:.4f}"
            f" | 95% CI {distilbert['ci95']}",
            f"gap (LLM minus DistilBERT): {gap['gap_points']:.2f} points | band: {gap['band']}",
            f"cost USD: total {cost['total']} | average {cost['average']}"
            f" | rows without cost {cost['rows_without_cost']}",
            f"response seconds: median {seconds['median']} | p95 {seconds['p95']}",
            *meta["notes"],
        ]
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--score-only", action="store_true", help="metrics from the CSV, no calls")
    a = parser.parse_args(argv)

    if a.score_only:
        meta = score_only(a.results_dir, a.out_dir)
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            print("OPENROUTER_API_KEY is not set; no call was made")
            return 1
        if any(c.isspace() or not c.isprintable() for c in api_key):
            print("OPENROUTER_API_KEY has whitespace or non-printable characters; no call was made")
            return 1
        meta = run(a.processed_dir, a.results_dir, a.out_dir, api_key)
    print(summary(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
