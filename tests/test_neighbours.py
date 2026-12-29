"""M3 B2 review fix F3: val messages near a new training row (fixtures in tmp_path only)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_varied import REF_INTENTS, REF_TEXTS, VOCAB, _message

import hotel_router.neighbours as neighbours
from hotel_router.synthetic import BitextReference, _best, _vectors

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts/11_val_neighbours.py"
MODELS = ("baseline", "baseline_varied", "distilbert", "distilbert_varied")
SECRET = "zzvalsentinel"
GOLD = "check_in"
WRONG = "bring_pets"
# One message per val row: 0 and 1 are copies of varied rows (near), 2 to 4 are not.
VAL_TEXTS = [f"{_message(f'val {i}')} {SECRET}" for i in range(5)]
RIGHT = {  # per model: which of the 5 in-list val rows it gets right
    "baseline": [1, 0, 1, 0, 0],
    "baseline_varied": [1, 1, 1, 1, 0],
    "distilbert": [0, 0, 1, 1, 1],
    "distilbert_varied": [1, 1, 0, 1, 1],
}


def _predictions(right: list[int]) -> pd.DataFrame:
    rows = [
        (text, GOLD, GOLD if ok else WRONG, 0.5, "synthetic_val")
        for text, ok in zip(VAL_TEXTS, right, strict=True)
    ]
    rows.append(("an off list one", "", GOLD, 0.5, "synthetic_val"))
    rows.append((VAL_TEXTS[0], GOLD, WRONG, 0.5, "bitext_val"))  # another set: ignored
    rows.reverse()  # matched by text, not by position
    return pd.DataFrame(rows, columns=["text", "gold", "predicted", "confidence", "set"])


def _project(root: Path) -> list[str]:
    """Only what script 11 may read: no test file exists. Returns its arguments."""
    processed, results = root / "processed", root / "results"
    processed.mkdir(parents=True)
    results.mkdir()
    pd.DataFrame({"instruction": REF_TEXTS, "intent": REF_INTENTS, "tags": "BL"}).to_csv(
        root / "raw.csv", index=False
    )
    train = pd.DataFrame({"text": [_message(f"train {i}") for i in range(5)], "intent": GOLD})
    train.assign(tags="BL").to_csv(processed / "bitext_train.csv", index=False)
    varied = [VAL_TEXTS[0].removesuffix(f" {SECRET}"), VAL_TEXTS[1], _message("varied alone")]
    pd.DataFrame({"text": varied, "intent": GOLD}).to_csv(
        processed / "varied_train.csv", index=False
    )
    pd.DataFrame(
        {
            "text": [*VAL_TEXTS, "an off list one"],
            "intent": [GOLD] * 5 + [""],
            "off_list_kind": [""] * 5 + ["spa"],
        }
    ).to_csv(processed / "synthetic_val.csv", index=False)
    for name in MODELS:
        _predictions(RIGHT[name]).to_csv(results / f"{name}_predictions_val.csv", index=False)
    return [
        f"--raw={root / 'raw.csv'}",
        f"--processed-dir={processed}",
        f"--results-dir={results}",
        f"--out={root / 'out' / 'neighbours.json'}",
    ]


def _script(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_script_writes_the_counts_and_never_text(tmp_path):
    args = _project(tmp_path)

    run = _script(args)

    assert run.returncode == 0, run.stderr
    out = tmp_path / "out/neighbours.json"
    saved = json.loads(out.read_text(encoding="utf-8"))

    def split(near_right, far_right):
        return {
            "near_right": near_right,
            "near_accuracy": round(near_right / 2, 4),
            "far_right": far_right,
            "far_accuracy": round(far_right / 3, 4),
        }

    assert saved == {
        "threshold": 0.8,
        "rows": 5,
        "near_rows": 2,
        "models": {
            "baseline": split(1, 1),
            "baseline_varied": split(2, 2),
            "distilbert": split(0, 3),
            "distilbert_varied": split(2, 2),
        },
        "paired_between_training_sets": {
            # baseline: varied alone right on rows 1 and 3, never the other way: p = 2 * 0.25
            "baseline": {"only_varied_right": 2, "only_bitext_right": 0, "p_value": 0.5},
            # distilbert: varied alone on rows 0 and 1, Bitext alone on row 2
            "distilbert": {"only_varied_right": 2, "only_bitext_right": 1, "p_value": 1.0},
        },
    }
    printed = run.stdout + run.stderr
    for line in (
        "val in-list rows: 5, near a new training row (>= 0.8): 2",
        "baseline: near 1 right (50.0%), far 1 right (33.3%)",
        "distilbert_varied: near 2 right (100.0%), far 2 right (66.7%)",
        "baseline, only varied right: 2, only Bitext right: 0, McNemar exact p = 0.5",
        "distilbert, only varied right: 2, only Bitext right: 1, McNemar exact p = 1",
    ):
        assert line in run.stdout, line
    assert SECRET not in printed + out.read_text()
    assert not [word for word in VOCAB if word in printed + out.read_text()]
    first = out.read_bytes()
    assert _script(args).returncode == 0
    assert out.read_bytes() == first


@pytest.mark.parametrize("damage", ["missing", "repeated", "repeated val", "extra", "gold"])
def test_a_prediction_row_that_does_not_match_raises_without_text(tmp_path, damage):
    args = _project(tmp_path)
    path = tmp_path / "results/distilbert_predictions_val.csv"
    if damage == "repeated val":
        path = tmp_path / "processed/synthetic_val.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    row = df.index[(df["text"] == VAL_TEXTS[2])][0]
    if damage == "missing":
        df = df.drop(row)
    elif damage == "repeated":
        df = pd.concat([df, df.loc[[row]]])
    elif damage == "repeated val":  # takes another row's place: the row counts still agree
        df.loc[df["text"] == VAL_TEXTS[3], "text"] = VAL_TEXTS[2]
    elif damage == "extra":
        df = pd.concat([df, df.loc[[row]].assign(text=f"another {SECRET}")])
    else:
        df.loc[row, "gold"] = WRONG
    df.to_csv(path, index=False)

    run = _script(args)

    assert run.returncode == 1
    assert "cannot match" in run.stderr and "Traceback" not in run.stderr
    assert SECRET not in run.stdout + run.stderr
    assert not (tmp_path / "out").exists()


def test_a_broken_val_file_prints_no_cell(tmp_path):
    args = _project(tmp_path)
    (tmp_path / "processed/synthetic_val.csv").write_text(f"{SECRET},check_in,spa\n")

    run = _script(args)

    assert run.returncode == 1
    assert "could not load (ValueError)" in run.stderr
    assert SECRET not in run.stdout + run.stderr


@pytest.mark.parametrize(("score", "near"), [(0.8, True), (0.7999, False)])
@pytest.mark.parametrize("which", [0, 1])
def test_either_score_at_the_threshold_makes_a_row_near(monkeypatch, which, score, near):
    ref = BitextReference.fit(REF_TEXTS, REF_INTENTS)
    calls = []

    def fake(queries, refs):
        scores = np.full(queries.shape[0], score if len(calls) == which else 0.0)
        calls.append(1)
        return scores, np.zeros(queries.shape[0], dtype=int)

    monkeypatch.setattr(neighbours, "_best", fake)

    assert neighbours.near_mask(ref, [_message("a")], [_message("b")]).tolist() == [near]


def test_a_row_near_only_by_the_known_words_score_is_near():
    ref = BitextReference.fit(REF_TEXTS, REF_INTENTS)
    base = _message("known")
    unused = " ".join(f"{word}{word}"[:7][::-1] + "pp" for word in VOCAB[:30])
    padded = f"{base} {unused}"
    plain, known = _vectors(ref, [padded])
    varied_plain, varied_known = _vectors(ref, [base])
    assert _best(plain, varied_plain)[0][0] < 0.8 <= _best(known, varied_known)[0][0]

    assert neighbours.near_mask(ref, [padded], [base]).tolist() == [True]
