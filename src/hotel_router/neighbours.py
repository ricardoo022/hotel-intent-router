"""Is the gain only on val messages that resemble a new training row? (plan M3 B2).

Splits the in-list synthetic val messages into "near" (either similarity score >= 0.8
against any varied_train row, with the one tool fitted on Bitext) and "far", counts
what each model gets right on both, and tests each model's two training sets against
each other. It reads raw Bitext, bitext_train, varied_train, synthetic_val and the
predictions files, never a test file. Counts only: no message text in the result or
in an error.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from hotel_router.baseline import read_predictions
from hotel_router.compare import mcnemar_exact
from hotel_router.synthetic import REVIEW_BAND, BitextReference, _best, _vectors, load_synthetic

NEAR = REVIEW_BAND[0]
MODELS = ("baseline", "baseline_varied", "distilbert", "distilbert_varied")
PAIRED = ("baseline", "distilbert")  # each against its `_varied` run


def near_mask(ref: BitextReference, texts, varied_texts) -> np.ndarray:
    """For each text: plain or known-words score >= NEAR against any new training row."""
    plain, known = _vectors(ref, texts)
    varied_plain, varied_known = _vectors(ref, varied_texts)
    return (_best(plain, varied_plain)[0] >= NEAR) | (_best(known, varied_known)[0] >= NEAR)


def right_by_text(val: pd.DataFrame, predictions: pd.DataFrame, name: str) -> np.ndarray:
    """Whether the model is right on each in-list val message, in val order. All or nothing."""
    rows = predictions[(predictions["set"] == "synthetic_val") & (predictions["gold"] != "")]
    if val["text"].duplicated().any() or rows["text"].duplicated().any():
        raise ValueError(f"cannot match {name}: a message appears more than once")
    both = val[["text", "intent"]].merge(rows, on="text", how="left")
    if len(rows) != len(val) or both["predicted"].isna().any():
        raise ValueError(
            f"cannot match {name}: {int(both['predicted'].notna().sum())} messages in common, "
            f"{len(val)} in synthetic val, {len(rows)} in the predictions"
        )
    if (both["gold"] != both["intent"]).any():
        raise ValueError(f"cannot match {name}: a message has a different gold intent")
    return (both["predicted"] == both["gold"]).to_numpy()


def paired_tests(right: dict[str, np.ndarray]) -> dict:
    """The same model trained on the two training sets: exact McNemar on the same messages."""
    out = {}
    for name in PAIRED:
        test = mcnemar_exact(right[f"{name}_varied"], right[name])
        out[name] = {
            "only_varied_right": test["only_a_right"],
            "only_bitext_right": test["only_b_right"],
            "p_value": test["p_value"],
        }
    return out


def _accuracy(right: np.ndarray) -> float | None:
    return round(float(right.mean()), 4) if len(right) else None


def summarize(near: np.ndarray, right: dict[str, np.ndarray]) -> dict:
    models = {
        name: {
            "near_right": int(ok[near].sum()),
            "near_accuracy": _accuracy(ok[near]),
            "far_right": int(ok[~near].sum()),
            "far_accuracy": _accuracy(ok[~near]),
        }
        for name, ok in right.items()
    }
    return {
        "threshold": NEAR,
        "rows": len(near),
        "near_rows": int(near.sum()),
        "models": models,
        "paired_between_training_sets": paired_tests(right),
    }


def load_in_list_val(processed_dir: str | Path) -> pd.DataFrame:
    path = Path(processed_dir) / "synthetic_val.csv"
    try:
        val = load_synthetic(path)
    except Exception as e:
        # `from None`: the loader's message can quote cells.
        raise ValueError(f"{path}: could not load ({type(e).__name__})") from None
    return val[val["intent"] != ""]


def run(ref: BitextReference, processed_dir: str | Path, results_dir: str | Path) -> dict:
    val = load_in_list_val(processed_dir)
    right = {
        name: right_by_text(
            val, read_predictions(Path(results_dir) / f"{name}_predictions_val.csv"), name
        )
        for name in MODELS
    }
    varied = pd.read_csv(Path(processed_dir) / "varied_train.csv", dtype=str, keep_default_na=False)
    return summarize(near_mask(ref, val["text"], varied["text"]), right)
