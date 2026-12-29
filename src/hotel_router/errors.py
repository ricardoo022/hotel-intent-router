"""M4 X1: list the misses and wrong picks of the weak reservation intents."""

from collections.abc import Sequence

import pandas as pd

from hotel_router.labels import INTENTS

WEAK_INTENTS: tuple[str, ...] = ("change_hotel_reservation", "cancel_hotel_reservation")
REQUIRED = ("text", "gold", "predicted", "confidence", "set")


def _rows(frame: pd.DataFrame) -> list[dict]:
    ordered = frame.sort_values(["confidence", "text"], kind="stable")
    return [
        {
            "text": row.text,
            "gold": row.gold or "off_list",
            "predicted": row.predicted,
            "confidence": round(float(row.confidence), 6),
        }
        for row in ordered.itertuples()
    ]


def intent_errors(
    predictions: pd.DataFrame,
    intents: Sequence[str] = WEAK_INTENTS,
    set_name: str = "synthetic_val",
) -> dict:
    missing = [c for c in REQUIRED if c not in predictions.columns]
    if missing:
        raise ValueError(f"predictions are missing columns: {missing}")
    unknown = [i for i in intents if i not in INTENTS]
    if unknown:
        raise ValueError(f"unknown intents: {unknown}")
    kept = predictions[predictions["set"] == set_name]
    if kept.empty:
        raise ValueError(f"no rows with set == {set_name!r}")
    result = {}
    for intent in intents:
        gold = kept["gold"] == intent
        predicted = kept["predicted"] == intent
        result[intent] = {
            "gold_rows": int(gold.sum()),
            "missed": _rows(kept[gold & ~predicted]),
            "wrongly_picked": _rows(kept[predicted & ~gold]),
        }
    return {"set": set_name, "rows": len(kept), "intents": result}
