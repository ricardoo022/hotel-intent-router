"""M2 baseline: TF-IDF word features + logistic regression, fixed settings, no search.

Fitted on one training file (Bitext train unless told otherwise) and scored on the three
validation files. It reads only that file, which must be in TRAIN_FILES, and the
validation files, so it cannot touch a test file.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from hotel_router.bitext import SEED
from hotel_router.labels import INTENTS
from hotel_router.synthetic import load_synthetic

# Plan M2 B1. JSON-friendly so the metrics file records them as written.
SETTINGS: dict = {
    "features": {"lowercase": True, "ngram_range": [1, 2], "min_df": 2, "sublinear_tf": False},
    "classifier": {
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 3000,
        "class_weight": None,
        "random_state": SEED,
    },
}

TRAIN_FILE = "bitext_train.csv"
VARIED_TRAIN_FILE = "bitext_varied_train.csv"
TRAIN_FILES = (TRAIN_FILE, VARIED_TRAIN_FILE)
# Output names of the committed results: each may hold only a run on its own training file.
RESERVED_NAMES = {
    "baseline": TRAIN_FILE,
    "distilbert": TRAIN_FILE,
    "baseline_varied": VARIED_TRAIN_FILE,
    "distilbert_varied": VARIED_TRAIN_FILE,
}
VAL_SETS = ("bitext_val", "synthetic_val", "synthetic_val_probes")
INPUT_FILES = (TRAIN_FILE, *(f"{name}.csv" for name in VAL_SETS))
COLUMNS = ["text", "gold", "predicted", "confidence", "set", "shortcut"]
DIGITS = 6  # confidence is stored rounded, and every metric is computed from the stored value


@dataclass(frozen=True)
class BaselineRun:
    model: Pipeline
    predictions: pd.DataFrame
    metrics: dict


def check_train_file(name: str) -> str:
    """The name itself, if it is an allowed training file. A path is refused."""
    if name not in TRAIN_FILES:
        raise ValueError(f"train file {name!r} is not allowed: use one of {TRAIN_FILES}")
    return name


def name_problem(name: str, train_file: str, other_model: str) -> str | None:
    """Why an output name may not be used, or None. `other_model` is the other script's prefix."""
    if not re.fullmatch(r"[a-z0-9_]+", name):
        return f"--name must match [a-z0-9_]+, got {name!r}"
    if name.startswith(other_model):
        return f"--name {name} is refused: names starting {other_model!r} belong to the other model"
    if RESERVED_NAMES.get(name, train_file) != train_file:
        return (
            f"--name {name} is only for {RESERVED_NAMES[name]}: with --train-file {train_file} "
            "it would overwrite results, use another --name"
        )
    return None


def _read_bitext(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["text", "intent"], dtype=str, keep_default_na=False)


def load_validation(processed_dir: Path) -> pd.DataFrame:
    """The three validation files as one table: text, gold, set, shortcut."""
    bitext = _read_bitext(processed_dir / "bitext_val.csv")
    synth = load_synthetic(processed_dir / "synthetic_val.csv")
    probes = load_synthetic(processed_dir / "synthetic_val_probes.csv", probes=True)
    parts = [
        pd.DataFrame({"text": bitext["text"], "gold": bitext["intent"], "shortcut": ""}),
        pd.DataFrame({"text": synth["text"], "gold": synth["intent"], "shortcut": ""}),
        pd.DataFrame(
            {"text": probes["text"], "gold": probes["intent"], "shortcut": probes["shortcut"]}
        ),
    ]
    for name, part in zip(VAL_SETS, parts, strict=True):
        part["set"] = name
    return pd.concat(parts, ignore_index=True)


def build_model() -> Pipeline:
    f = SETTINGS["features"]
    return Pipeline(
        [
            (
                "features",
                TfidfVectorizer(
                    lowercase=f["lowercase"],
                    ngram_range=tuple(f["ngram_range"]),
                    min_df=f["min_df"],
                    sublinear_tf=f["sublinear_tf"],
                ),
            ),
            ("classifier", LogisticRegression(**SETTINGS["classifier"])),
        ]
    )


def predict(model: Pipeline, val: pd.DataFrame) -> pd.DataFrame:
    probs = model.predict_proba(val["text"])
    out = val.copy()
    out["predicted"] = model.classes_[probs.argmax(axis=1)]
    out["confidence"] = probs.max(axis=1).round(DIGITS)
    return out[COLUMNS]


def _intent_scores(rows: pd.DataFrame) -> dict:
    gold, pred = rows["gold"], rows["predicted"]
    labels = list(INTENTS)
    recall = recall_score(gold, pred, labels=labels, average=None, zero_division=0)
    macro_f1 = f1_score(gold, pred, labels=labels, average="macro", zero_division=0)
    return {
        "rows": len(rows),
        "accuracy": round(accuracy_score(gold, pred), 4),
        "macro_f1": round(macro_f1, 4),
        "recall_per_intent": {i: round(float(r), 4) for i, r in zip(INTENTS, recall, strict=True)},
    }


def metrics(predictions: pd.DataFrame) -> dict:
    """Every number in the metrics file, computed from the predictions table alone."""
    by_set = {name: predictions[predictions["set"] == name] for name in VAL_SETS}

    synth = by_set["synthetic_val"]
    off_list = synth["gold"] == ""
    synth_scores = _intent_scores(synth[~off_list])
    synth_scores.pop("rows")
    synth_scores = {
        "in_list_rows": int((~off_list).sum()),
        "off_list_rows": int(off_list.sum()),
        **synth_scores,
        # Off-list is the positive class; a less confident prediction should mean off-list.
        "off_list_auroc": round(roc_auc_score(off_list, 1 - synth["confidence"]), 4),
    }

    probes = by_set["synthetic_val_probes"]
    wrong = probes[probes["gold"] != probes["predicted"]]
    return {
        "bitext_val": _intent_scores(by_set["bitext_val"]),
        "synthetic_val": synth_scores,
        "synthetic_val_probes": {
            "rows": len(probes),
            "right": len(probes) - len(wrong),
            "wrong": len(wrong),
            "wrong_probes": wrong[["text", "shortcut", "gold", "predicted"]].to_dict("records"),
        },
    }


def run(processed_dir: str | Path, train_file: str = TRAIN_FILE) -> BaselineRun:
    """Fit one model on the training file, score it on the validation sets."""
    check_train_file(train_file)
    processed_dir = Path(processed_dir)
    train = _read_bitext(processed_dir / train_file)
    val = load_validation(processed_dir)
    model = build_model().fit(train["text"], train["intent"])
    predictions = predict(model, val)
    trained_on = {"settings": SETTINGS, "train_file": train_file, "train_rows": len(train)}
    return BaselineRun(model, predictions, {**trained_on, **metrics(predictions)})


def write_outputs(
    result: BaselineRun, out_dir: str | Path, name: str = "baseline"
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"{name}_metrics.json"
    predictions_path = out_dir / f"{name}_predictions_val.csv"
    text = json.dumps(result.metrics, indent=2, ensure_ascii=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8")
    result.predictions.to_csv(predictions_path, index=False, float_format=f"%.{DIGITS}f")
    return metrics_path, predictions_path


def read_predictions(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["confidence"] = df["confidence"].astype(float)
    return df
