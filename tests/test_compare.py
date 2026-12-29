"""M3 B1: DistilBERT against the M2 baseline on the 230 in-list synthetic val messages."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.baseline import metrics, read_predictions
from hotel_router.compare import (
    band,
    bootstrap_macro_f1_ci,
    class_size_vs_recall,
    mcnemar_exact,
    recall_side_by_side,
    rerun_agreement,
    vs_baseline,
)
from hotel_router.labels import INTENTS

RESULTS = Path(__file__).resolve().parent.parent / "results"


@pytest.fixture(scope="module")
def baseline() -> pd.DataFrame:
    return read_predictions(RESULTS / "baseline_predictions_val.csv")


def _in_list(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions[(predictions["set"] == "synthetic_val") & (predictions["gold"] != "")]


def _pairs(only_a: int, only_b: int, both: int = 5, neither: int = 3):
    a = [True] * only_a + [False] * only_b + [True] * both + [False] * neither
    b = [False] * only_a + [True] * only_b + [True] * both + [False] * neither
    return a, b


@pytest.mark.parametrize(
    ("only_a", "only_b", "p"),
    [
        # Two-sided exact binomial on the disagreements, worked by hand.
        (0, 0, 1.0),  # no disagreement, no evidence
        (3, 3, 1.0),  # 2 * 42/64 is above 1, so it is capped
        (5, 0, 2 / 32),
        (0, 5, 2 / 32),  # the same either way round
        (8, 2, 2 * (1 + 10 + 45) / 1024),
    ],
)
def test_mcnemar_exact_matches_hand_computed_cases(only_a, only_b, p):
    result = mcnemar_exact(*_pairs(only_a, only_b))
    assert (result["only_a_right"], result["only_b_right"]) == (only_a, only_b)
    assert result["p_value"] == pytest.approx(p, rel=1e-12)


def test_mcnemar_exact_on_the_plan_example():
    # 40 vs 10: one tail is sum(C(50, k), k <= 10) / 2^50 = 1.19e-5; two-sided doubles it.
    assert mcnemar_exact(*_pairs(40, 10))["p_value"] == pytest.approx(2.386e-5, rel=1e-3)


def test_bootstrap_ci_is_deterministic_and_contains_the_point_estimate(baseline):
    rows = _in_list(baseline)
    first = bootstrap_macro_f1_ci(rows["gold"], rows["predicted"])
    assert first == bootstrap_macro_f1_ci(rows["gold"], rows["predicted"])
    low, high = first["ci95"]
    assert first["macro_f1"] == metrics(baseline)["synthetic_val"]["macro_f1"]
    assert low < first["macro_f1"] < high
    assert first["ci95"] != bootstrap_macro_f1_ci(rows["gold"], rows["predicted"], seed=7)["ci95"]


def test_bootstrap_ci_of_a_perfect_model_with_every_intent_in_every_resample():
    gold = pd.Series(list(INTENTS) * 200)
    assert bootstrap_macro_f1_ci(gold, gold, resamples=50) == {
        "macro_f1": 1.0,
        "ci95": [1.0, 1.0],
    }


def test_recall_side_by_side_keeps_each_models_number_per_intent():
    ours = {i: 0.9 for i in INTENTS}
    base = {i: 0.1 for i in INTENTS}
    table = recall_side_by_side(ours, base)
    assert list(table) == list(INTENTS)
    assert table["invoices"] == {"baseline": 0.1, "distilbert": 0.9}


def _perfect(baseline: pd.DataFrame) -> pd.DataFrame:
    """A model that gets every labelled row right, in a different row order."""
    out = baseline.copy()
    out["predicted"] = out["gold"].where(out["gold"] != "", out["predicted"])
    return out.sample(frac=1, random_state=1)


def test_vs_baseline_matches_rows_by_text_not_by_position(baseline):
    result = vs_baseline(_perfect(baseline), baseline)
    rows = _in_list(baseline)
    wrong = int((rows["gold"] != rows["predicted"]).sum())
    assert result["in_list_rows"] == 230
    assert result["mcnemar"]["only_distilbert_right"] == wrong
    assert result["mcnemar"]["only_baseline_right"] == 0
    assert result["distilbert"] == {"macro_f1": 1.0, "ci95": [1.0, 1.0]}
    base = metrics(baseline)["synthetic_val"]
    assert result["baseline"]["macro_f1"] == base["macro_f1"]
    assert result["recall_per_intent"]["invoices"] == {
        "baseline": base["recall_per_intent"]["invoices"],
        "distilbert": 1.0,
    }


@pytest.mark.parametrize("damage", ["missing", "extra", "duplicate", "gold"])
def test_vs_baseline_refuses_an_incomplete_match(baseline, damage):
    first = _in_list(baseline).index[0]
    damaged = baseline.copy()
    if damage == "missing":
        damaged = damaged.drop(index=first)
    elif damage == "extra":
        damaged.loc[len(damaged)] = {**damaged.loc[first].to_dict(), "text": "not in the baseline"}
    elif damage == "duplicate":
        damaged.loc[len(damaged)] = damaged.loc[first].to_dict()
    else:
        other = next(i for i in INTENTS if i != damaged.loc[first, "gold"])
        damaged.loc[first, "gold"] = other
    with pytest.raises(ValueError, match="baseline"):
        vs_baseline(damaged, baseline)


def _rerun_rows(n: int = 200) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "set": ["bitext_val"] * n,
            "text": [f"message {i}" for i in range(n)],
            "predicted": ["book_hotel"] * n,
            "confidence": ["0.900000"] * n,
        }
    )


def test_rerun_passes_when_99_percent_or_more_agree():
    first, second = _rerun_rows(), _rerun_rows()
    second.loc[:1, "predicted"] = "invoices"  # 2 of 200 differ: 99%
    second.loc[5, "confidence"] = "0.870000"
    r = rerun_agreement(first, second.sample(frac=1, random_state=0))  # row order is irrelevant
    assert (r["rows"], r["rows_same"], r["passed"]) == (200, 198, True)
    assert r["largest_confidence_difference"] == pytest.approx(0.03)


def test_rerun_fails_below_99_percent():
    second = _rerun_rows()
    second.loc[:2, "predicted"] = "invoices"  # 3 of 200 differ: 98.5%
    assert rerun_agreement(_rerun_rows(), second)["passed"] is False


@pytest.mark.parametrize(
    "damage",
    ["drop_row", "other_text", "duplicate_key"],
)
def test_rerun_fails_loudly_when_the_files_hold_different_rows(damage):
    second = _rerun_rows()
    if damage == "drop_row":
        second = second.iloc[1:]
    elif damage == "other_text":
        second.loc[0, "text"] = "something else"
    else:
        second.loc[1, "text"] = second.loc[0, "text"]
    with pytest.raises(ValueError):
        rerun_agreement(_rerun_rows(), second)


def test_rerun_reports_agreement_per_set():
    first, second = _rerun_rows(200), _rerun_rows(200)
    first["set"] = ["bitext_val"] * 100 + ["synthetic_val"] * 80 + ["synthetic_val_probes"] * 20
    second["set"] = first["set"]
    second.loc[[0, 1], "predicted"] = "invoices"  # two bitext_val rows
    second.loc[190, "predicted"] = "invoices"  # one probes row
    per_set = rerun_agreement(first, second)["per_set"]
    assert per_set["bitext_val"] == {"rows": 100, "rows_same": 98, "share_same": 0.98}
    assert per_set["synthetic_val"] == {"rows": 80, "rows_same": 80, "share_same": 1.0}
    assert per_set["synthetic_val_probes"] == {"rows": 20, "rows_same": 19, "share_same": 0.95}


def test_rerun_script_records_hashes_names_sets_and_note(tmp_path):
    first, second = _rerun_rows(), _rerun_rows()
    first.to_csv(tmp_path / "a.csv", index=False)
    second.to_csv(tmp_path / "b.csv", index=False)
    out = tmp_path / "check.json"
    script = Path(__file__).resolve().parent.parent / "scripts/06_compare_reruns.py"
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "a.csv"), str(tmp_path / "b.csv"),
         "--note", "same device", "--write", str(out)],
        capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "bitext_val: 200 of 200 rows (100.0000%)" in done.stdout
    record = json.loads(out.read_text())
    assert record["first"] == {
        "file": "a.csv",
        "sha256": hashlib.sha256((tmp_path / "a.csv").read_bytes()).hexdigest(),
    }
    assert record["second"]["file"] == "b.csv"
    assert record["note"] == "same device"
    assert record["per_set"]["bitext_val"]["rows"] == 200


def test_class_size_numbers_quoted_in_the_audit_come_from_the_committed_files():
    """Audit 2026-11-26 (class weights): row counts, Spearman, predicted counts."""
    train = pd.read_csv(
        Path(__file__).resolve().parent.parent / "data/processed/bitext_train.csv",
        dtype=str,
        keep_default_na=False,
    )
    predictions = read_predictions(RESULTS / "distilbert_predictions_val.csv")
    r = class_size_vs_recall(train, predictions)
    rows = r["train_rows"]
    assert (rows["book_hotel"], rows["check_hotel_facilities"], rows["redeem_points"]) == (
        1261,
        658,
        405,
    )
    assert (min(rows.values()), max(rows.values())) == (405, 1261)
    assert rows["change_hotel_reservation"] == 1133
    assert r["spearman"] == pytest.approx(-0.295, abs=0.001)
    assert r["spearman_p"] == pytest.approx(0.171, abs=0.001)
    assert r["recall"]["book_hotel"] == 0.2 and r["recall"]["redeem_points"] == 1.0
    assert r["predicted"]["change_hotel_reservation"] == 25
    assert r["predicted"]["cancel_hotel_reservation"] == 26
    assert r["predicted_wrong"]["change_hotel_reservation"] == 19
    assert r["predicted_wrong"]["cancel_hotel_reservation"] == 20
    assert r["predicted"].get("check_hotel_facilities", 0) == 0


@pytest.mark.parametrize(
    ("gap", "expected"),
    [
        (2.94, "pass"),
        (2.96, "about 5, inconclusive"),  # rounds to 3.0
        (7.0, "about 5, inconclusive"),
        (7.04, "about 5, inconclusive"),  # rounds to 7.0
        (7.06, "miss"),
    ],
)
def test_band_edges(gap, expected):
    assert band(gap) == expected
