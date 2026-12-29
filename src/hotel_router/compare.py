"""Two models on the same 230 in-list synthetic val messages (plan M3, B1).

230 messages leave a wide margin, so each macro-F1 gets a bootstrap interval, and the
gap between the models is tested with an exact McNemar test, which looks only at the
messages where one model is right and the other wrong (Dietterich 1998).
"""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from hotel_router.baseline import metrics
from hotel_router.bitext import SEED
from hotel_router.labels import INTENTS

RESAMPLES = 2000


def band(gap_points: float) -> str:
    gap = round(gap_points, 1)
    if gap < 3.0:
        return "pass"
    return "about 5, inconclusive" if gap <= 7.0 else "miss"


def bootstrap_macro_f1_ci(gold, predicted, resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """Macro-F1 over the 23 intents with a percentile 95% interval over resampled rows."""
    gold, predicted = np.asarray(gold, dtype=str), np.asarray(predicted, dtype=str)
    labels = list(INTENTS)

    def score(rows) -> float:
        return f1_score(
            gold[rows], predicted[rows], labels=labels, average="macro", zero_division=0
        )

    rng = np.random.default_rng(seed)
    samples = [score(rng.integers(0, len(gold), len(gold))) for _ in range(resamples)]
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "macro_f1": round(float(score(slice(None))), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
    }


def mcnemar_exact(a_right, b_right) -> dict:
    """Two-sided exact McNemar: are the disagreements split like coin flips?"""
    a, b = np.asarray(a_right, dtype=bool), np.asarray(b_right, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return {"only_a_right": only_a, "only_b_right": only_b, "p_value": min(1.0, 2 * tail / 2**n)}


def recall_side_by_side(ours: dict, baseline: dict) -> dict:
    return {i: {"baseline": baseline[i], "distilbert": ours[i]} for i in INTENTS}


def _in_list(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = predictions[(predictions["set"] == "synthetic_val") & (predictions["gold"] != "")]
    return rows[["set", "text", "gold", "predicted"]]


def _matched(ours: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """In-list synthetic val rows of both models, matched by (set, text). All or nothing."""
    ours, baseline = _in_list(ours), _in_list(baseline)
    for name, rows in (("this run", ours), ("the baseline", baseline)):
        if rows.duplicated(["set", "text"]).any():
            raise ValueError(f"cannot match the baseline: repeated message in {name}")
    both = ours.merge(baseline, on=["set", "text"], suffixes=("", "_baseline"))
    if not len(both) == len(ours) == len(baseline):
        raise ValueError(
            f"cannot match the baseline: {len(both)} messages in common, "
            f"{len(ours)} in this run, {len(baseline)} in the baseline"
        )
    if (both["gold"] != both["gold_baseline"]).any():
        raise ValueError("cannot match the baseline: a message has a different gold intent")
    return both


def vs_baseline(predictions: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    """The comparison block of the metrics file, from the two predictions tables."""
    both = _matched(predictions, baseline)
    test = mcnemar_exact(
        both["predicted"] == both["gold"], both["predicted_baseline"] == both["gold"]
    )
    return {
        "in_list_rows": len(both),
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED},
        "baseline": bootstrap_macro_f1_ci(both["gold"], both["predicted_baseline"]),
        "distilbert": bootstrap_macro_f1_ci(both["gold"], both["predicted"]),
        "mcnemar": {
            "only_distilbert_right": test["only_a_right"],
            "only_baseline_right": test["only_b_right"],
            "p_value": test["p_value"],
        },
        "recall_per_intent": recall_side_by_side(
            metrics(predictions)["synthetic_val"]["recall_per_intent"],
            metrics(baseline)["synthetic_val"]["recall_per_intent"],
        ),
    }


RERUN_MIN_SAME = 0.99  # a rerun on another device must predict the same intent on this share


def rerun_agreement(first: pd.DataFrame, second: pd.DataFrame, min_same: float = RERUN_MIN_SAME):
    """Compare two prediction files of the same model, matching rows by (set, text).

    Raises ValueError unless both files hold exactly the same rows, each once.
    """
    keys = ["set", "text"]
    for name, rows in (("first", first), ("second", second)):
        if rows.duplicated(keys).any():
            raise ValueError(f"{name} file has a (set, text) pair more than once")
    if len(first) != len(second):
        raise ValueError(f"the files have {len(first)} and {len(second)} rows")
    both = first.merge(second, on=keys, suffixes=("_1", "_2"))
    if len(both) != len(first):
        raise ValueError(f"only {len(both)} of {len(first)} rows appear in both files")
    same = int((both["predicted_1"] == both["predicted_2"]).sum())
    gap = (both["confidence_1"].astype(float) - both["confidence_2"].astype(float)).abs().max()
    per_set = {}
    for name, rows in both.groupby("set", sort=True):
        n_same = int((rows["predicted_1"] == rows["predicted_2"]).sum())
        per_set[name] = {"rows": len(rows), "rows_same": n_same, "share_same": n_same / len(rows)}
    return {
        "rows": len(both),
        "rows_same": same,
        "share_same": same / len(both),
        "largest_confidence_difference": float(gap),
        "per_set": per_set,
        "min_share_same": min_same,
        "passed": same / len(both) >= min_same,
    }


def class_size_vs_recall(train: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    """Does a bigger training class mean a better recall? (audit 2026-11-26, class weights).

    Uses the 230 in-list synthetic val rows. Returns training rows per intent, recall per
    intent, the Spearman rank correlation between the two (with its p-value), how often each
    intent was predicted, and how many of those predictions were wrong.
    """
    from scipy.stats import spearmanr

    rows = predictions[(predictions["set"] == "synthetic_val") & (predictions["gold"] != "")]
    counts = train["intent"].value_counts()
    train_rows = {intent: int(counts.get(intent, 0)) for intent in INTENTS}
    right = rows["gold"] == rows["predicted"]
    recall = right.groupby(rows["gold"]).mean().round(4).to_dict()
    result = spearmanr([train_rows[i] for i in INTENTS], [recall[i] for i in INTENTS])
    wrong = rows[~right]["predicted"].value_counts()
    return {
        "train_rows": train_rows,
        "recall": recall,
        "spearman": float(result.statistic),
        "spearman_p": float(result.pvalue),
        "predicted": rows["predicted"].value_counts().to_dict(),
        "predicted_wrong": wrong.to_dict(),
    }
