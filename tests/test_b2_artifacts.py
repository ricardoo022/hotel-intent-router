"""M3 B2 review fix F2: the committed B2 files agree with each other.

Never reads a synthetic_test or bitext_test file, and never needs the writer's file.
Only the full neighbour recompute needs the raw Bitext file (skipped without it).
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.baseline import (
    VARIED_TRAIN_FILE,
    metrics,
    read_predictions,
    run,
    write_outputs,
)
from hotel_router.compare import rerun_agreement, vs_baseline
from hotel_router.labels import INTENTS
from hotel_router.neighbours import MODELS, load_in_list_val, paired_tests, right_by_text
from hotel_router.neighbours import run as run_neighbours
from hotel_router.synthetic import build_reference
from hotel_router.varied import (
    META_KEYS,
    MIN_PER_INTENT,
    blind_sample,
    build_brief,
    load_meta,
    load_written,
    score_blind_check,
)

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data/processed"
VARIED_DIR = REPO / "data/varied"
RESULTS = REPO / "results"
VARIED = PROCESSED / "varied_train.csv"
RAW_BITEXT = REPO / "data/raw/bitext/bitext_hospitality.csv"
needs_bitext = pytest.mark.skipif(not RAW_BITEXT.exists(), reason="raw Bitext not downloaded")


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def report() -> dict:
    return _json(RESULTS / "data_report.json")


def test_the_combined_file_is_bitext_train_then_the_varied_rows_with_empty_tags():
    added = _csv(VARIED).assign(tags="")
    rows = added.to_csv(index=False, header=False, lineterminator="\n").encode("utf-8")
    expected = (PROCESSED / "bitext_train.csv").read_bytes() + rows

    # A bare flag: a diff of two training files would be unreadable.
    same = (PROCESSED / VARIED_TRAIN_FILE).read_bytes() == expected
    assert same


def test_the_varied_rows_match_the_report(report):
    varied, section = _csv(VARIED), report["varied"]
    counts = varied["intent"].value_counts().to_dict()

    assert set(counts) <= set(INTENTS)
    per_intent = {intent: counts.get(intent, 0) for intent in INTENTS}
    assert per_intent == section["per_intent_kept"]
    assert min(per_intent.values()) >= MIN_PER_INTENT
    assert len(varied) == section["rows_kept"]
    assert len(_csv(PROCESSED / VARIED_TRAIN_FILE)) == section["combined_train_rows"]


def test_the_brief_and_the_writer_record_match(report):
    meta_path, brief_path = VARIED_DIR / "writer_meta.json", VARIED_DIR / "writer_brief.txt"
    meta = _json(meta_path)

    assert _sha(brief_path) == meta["brief_sha256"]
    assert report["varied"]["writer"] == {key: meta[key] for key in META_KEYS}
    assert load_meta(meta_path) == report["varied"]["writer"]  # refuses a Claude writer
    current = build_brief(REPO / "docs/labelling-guide.md", PROCESSED / "synthetic_val_probes.csv")
    assert brief_path.read_bytes() == current.encode("utf-8")


def test_the_report_row_counts_add_up(report):
    section = report["varied"]
    dropped = section["dropped_within_file"] + section["dropped_leakage_rows"]

    assert section["rows_written"] - dropped == section["rows_kept"]
    assert sum(section["per_intent_written"].values()) == section["rows_written"]


def test_the_report_was_built_with_the_same_raw_file(report):
    assert report["varied"]["raw_bitext_sha256"] == report["bitext"]["raw_file_sha256"]


def test_the_kept_labels_rescore_to_the_blind_check_record():
    record = _json(VARIED_DIR / "blind_check.json")
    labels_path = VARIED_DIR / "blind_check_labels.csv"

    rescored = score_blind_check(blind_sample(load_written(VARIED)), _csv(labels_path))

    assert record == rescored | {
        "file_sha256": _sha(VARIED),
        "labels_sha256": _sha(labels_path),
        "checker": record["checker"],
    }
    assert record["checker"].strip()


def test_the_varied_baseline_files_match_a_fresh_run(tmp_path):
    result = run(PROCESSED, VARIED_TRAIN_FILE)

    for path in write_outputs(result, tmp_path, "baseline_varied"):
        same = path.read_bytes() == (RESULTS / path.name).read_bytes()
        assert same, path.name
    default = _json(RESULTS / "baseline_metrics.json")
    assert _json(RESULTS / "baseline_varied_metrics.json")["settings"] == default["settings"]


@pytest.mark.parametrize("name", ["baseline_varied", "distilbert_varied"])
def test_the_varied_scores_recompute_from_the_predictions(name):
    saved = _json(RESULTS / f"{name}_metrics.json")
    predictions = read_predictions(RESULTS / f"{name}_predictions_val.csv")

    for key, value in metrics(predictions).items():
        assert saved[key] == value, key
    if name == "distilbert_varied":
        baseline = read_predictions(RESULTS / "baseline_varied_predictions_val.csv")
        assert saved["vs_baseline"] == vs_baseline(predictions, baseline)


def test_the_neighbour_figures_recompute_from_the_predictions():
    saved = _json(RESULTS / "b2_val_neighbours.json")
    val = load_in_list_val(PROCESSED)
    right = {
        name: right_by_text(val, read_predictions(RESULTS / f"{name}_predictions_val.csv"), name)
        for name in MODELS
    }
    near, far = saved["near_rows"], len(val) - saved["near_rows"]

    assert saved["threshold"] == 0.8
    assert saved["rows"] == len(val)
    assert 0 <= near <= len(val)
    assert saved["paired_between_training_sets"] == paired_tests(right)
    assert set(saved["models"]) == set(MODELS)
    for name, m in saved["models"].items():
        assert m["near_right"] + m["far_right"] == right[name].sum(), name
        for part, rows in (("near", near), ("far", far)):
            assert 0 <= m[f"{part}_right"] <= rows, name
            expected = round(m[f"{part}_right"] / rows, 4) if rows else None
            assert m[f"{part}_accuracy"] == expected, name


@needs_bitext
def test_the_neighbour_file_recomputes_in_full():
    ref = build_reference(RAW_BITEXT, PROCESSED / "bitext_train.csv")

    result = run_neighbours(ref, PROCESSED, RESULTS)

    assert _json(RESULTS / "b2_val_neighbours.json") == result


def test_the_rerun_check_describes_the_committed_predictions():
    record = _json(RESULTS / "distilbert_varied_rerun_check.json")
    paths = {
        "first": RESULTS / "distilbert_varied_predictions_val.csv",
        "second": RESULTS / "distilbert_varied_predictions_val_rerun.csv",
    }
    files = {key: {"file": path.name, "sha256": _sha(path)} for key, path in paths.items()}

    result = rerun_agreement(*(_csv(path) for path in paths.values()))

    # The same six-decimal rounding as scripts/06_compare_reruns.py.
    for key in ("share_same", "largest_confidence_difference"):
        result[key] = round(result[key], 6)
    for part in result["per_set"].values():
        part["share_same"] = round(part["share_same"], 6)
    assert record == files | {"note": record["note"]} | result
    assert record["passed"] is True
