"""M2 B1: the TF-IDF + logistic regression baseline, scored on the validation sets."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from hotel_router.baseline import (
    INPUT_FILES,
    check_train_file,
    metrics,
    read_predictions,
    run,
    write_outputs,
)

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data/processed"
SCRIPT = REPO / "scripts/04_train_baseline.py"
TEST_FILES = ("bitext_test.csv", "synthetic_test.csv", "synthetic_test_probes.csv")

# The settings written in the M2 plan (milestones.md, B1), word for word.
PLAN_SETTINGS = {
    "features": {
        "lowercase": True,
        "ngram_range": [1, 2],
        "min_df": 2,
        "sublinear_tf": False,
    },
    "classifier": {
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 3000,
        "class_weight": None,
        "random_state": 42,
    },
}


@pytest.fixture(scope="module")
def only_inputs(tmp_path_factory) -> Path:
    """A processed folder holding the four input files and no test file."""
    d = tmp_path_factory.mktemp("processed")
    for name in INPUT_FILES:
        shutil.copy(PROCESSED / name, d / name)
    return d


@pytest.fixture(scope="module")
def fits(only_inputs) -> list:
    """Count every classifier fit made by one run on the real data."""
    calls = []
    original = LogisticRegression.fit

    def counting_fit(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    LogisticRegression.fit = counting_fit
    try:
        result = run(only_inputs)
    finally:
        LogisticRegression.fit = original
    return [result, calls]


@pytest.fixture(scope="module")
def result(fits):
    return fits[0]


def test_never_opens_a_test_file(result, only_inputs):
    assert not any((only_inputs / name).exists() for name in TEST_FILES)
    assert len(result.predictions) > 0


def test_a_missing_input_file_stops_the_run(tmp_path):
    for name in INPUT_FILES[:-1]:
        shutil.copy(PROCESSED / name, tmp_path / name)
    with pytest.raises(FileNotFoundError):
        run(tmp_path)


def test_settings_are_the_plan_settings_and_one_model_is_fitted(fits):
    result, calls = fits
    assert result.metrics["settings"] == PLAN_SETTINGS
    assert len(calls) == 1
    # The fitted model itself uses these settings, not only the dict written to the JSON.
    features = result.model.named_steps["features"].get_params()
    classifier = result.model.named_steps["classifier"]
    for key, value in PLAN_SETTINGS["features"].items():
        assert features[key] == (tuple(value) if key == "ngram_range" else value), key
    for key, value in PLAN_SETTINGS["classifier"].items():
        assert classifier.get_params()[key] == value, key
    assert classifier.n_iter_.max() < PLAN_SETTINGS["classifier"]["max_iter"]  # converged


def test_vocabulary_comes_from_bitext_train_only(result):
    train = pd.read_csv(PROCESSED / "bitext_train.csv", dtype=str, keep_default_na=False)
    vocab = set(result.model.named_steps["features"].vocabulary_)
    from_train = CountVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2).fit(train["text"])
    assert vocab == set(from_train.vocabulary_)

    val_texts = result.predictions["text"]
    all_train = CountVectorizer(lowercase=True, ngram_range=(1, 2)).fit(train["text"])
    in_val = CountVectorizer(lowercase=True, ngram_range=(1, 2)).fit(val_texts)
    only_in_val = set(in_val.vocabulary_) - set(all_train.vocabulary_)
    assert only_in_val  # the check has something to catch
    assert not vocab & only_in_val


def test_every_validation_row_appears_once(result):
    report = json.loads((REPO / "results/data_report.json").read_text())
    files = report["synthetic"]["files"]
    counts = result.predictions["set"].value_counts().to_dict()
    assert counts == {
        "bitext_val": report["bitext"]["rows"]["val"],
        "synthetic_val": files["synthetic_val"]["rows"],
        "synthetic_val_probes": files["synthetic_val_probes"]["rows"],
    }
    assert counts == {"bitext_val": 1680, "synthetic_val": 280, "synthetic_val_probes": 18}
    synth = result.predictions[result.predictions["set"] == "synthetic_val"]
    assert (synth["gold"] == "").sum() == 50
    assert not result.predictions.duplicated(["set", "text"]).any()


def test_bitext_val_accuracy_is_near_the_bag_of_words_figure(result):
    assert abs(result.metrics["bitext_val"]["accuracy"] - 0.984) <= 0.02


def test_confidence_is_the_top_class_probability(result):
    val = result.predictions
    probs = result.model.predict_proba(val["text"])
    assert val["confidence"].tolist() == pytest.approx(probs.max(axis=1), abs=1e-6)
    top = result.model.classes_[probs.argmax(axis=1)]
    assert val["predicted"].tolist() == top.tolist()


def _rows(*rows):
    cols = ["text", "gold", "predicted", "confidence", "set", "shortcut"]
    return pd.DataFrame([dict(zip(cols, r, strict=True)) for r in rows])


def test_off_list_rows_count_only_towards_auroc():
    pred = _rows(
        ("a", "book_hotel", "book_hotel", 0.9, "synthetic_val", ""),
        ("b", "book_hotel", "cancel_reservation", 0.6, "synthetic_val", ""),
        ("c", "", "book_hotel", 0.7, "synthetic_val", ""),
        ("d", "", "book_hotel", 0.5, "synthetic_val", ""),
        ("e", "book_hotel", "book_hotel", 0.99, "bitext_val", ""),
        ("f", "book_hotel", "book_hotel", 0.1, "synthetic_val_probes", "room"),
    )
    m = metrics(pred)["synthetic_val"]
    assert m["accuracy"] == 0.5  # 1 of the 2 in-list rows; off-list rows ignored
    assert m["in_list_rows"] == 2 and m["off_list_rows"] == 2
    # Off-list scored by 1 - confidence: off-list {0.3, 0.5} vs in-list {0.1, 0.4}.
    # Pairs where off-list scores higher: (0.3>0.1), (0.5>0.1), (0.5>0.4) = 3 of 4.
    assert m["off_list_auroc"] == 0.75


def test_wrong_probes_report_their_shortcut_word():
    pred = _rows(
        ("x", "book_hotel", "book_hotel", 0.9, "bitext_val", ""),
        ("y", "book_hotel", "book_hotel", 0.9, "synthetic_val", ""),
        ("z", "", "book_hotel", 0.5, "synthetic_val", ""),
        (
            "p1",
            "check_hotel_reservation",
            "change_hotel_reservation",
            0.8,
            "synthetic_val_probes",
            "changed",
        ),
        ("p2", "book_hotel", "book_hotel", 0.7, "synthetic_val_probes", "room"),
    )
    probes = metrics(pred)["synthetic_val_probes"]
    assert probes["right"] == 1 and probes["wrong"] == 1
    assert probes["wrong_probes"] == [
        {
            "text": "p1",
            "shortcut": "changed",
            "gold": "check_hotel_reservation",
            "predicted": "change_hotel_reservation",
        }
    ]


@pytest.fixture(scope="module")
def script_runs(only_inputs, tmp_path_factory) -> list[Path]:
    outs = []
    for _ in range(2):
        out = tmp_path_factory.mktemp("results")
        subprocess.run(
            [sys.executable, SCRIPT, "--processed-dir", only_inputs, "--out-dir", out],
            check=True,
            capture_output=True,
        )
        outs.append(out)
    return outs


def test_two_runs_give_byte_identical_files(script_runs):
    a, b = script_runs
    for name in ("baseline_metrics.json", "baseline_predictions_val.csv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_metrics_can_be_recomputed_from_the_predictions_file(script_runs):
    out = script_runs[0]
    saved = json.loads((out / "baseline_metrics.json").read_text())
    recomputed = metrics(read_predictions(out / "baseline_predictions_val.csv"))
    run_info = ("settings", "train_file", "train_rows")
    assert {k: v for k, v in saved.items() if k not in run_info} == recomputed


def test_the_file_keeps_every_stored_digit_of_confidence(script_runs, result):
    written = read_predictions(script_runs[0] / "baseline_predictions_val.csv")
    assert written["confidence"].tolist() == result.predictions["confidence"].tolist()


def test_committed_results_and_docs_match_a_fresh_run(script_runs):
    for name in ("baseline_metrics.json", "baseline_predictions_val.csv"):
        assert (REPO / "results" / name).read_bytes() == (script_runs[0] / name).read_bytes(), name

    m = json.loads((script_runs[0] / "baseline_metrics.json").read_text())
    synth, probes = m["synthetic_val"], m["synthetic_val_probes"]
    bar = (
        f"synthetic val accuracy {synth['accuracy']:.1%}, macro-F1 {synth['macro_f1']:.3f}, "
        f"off-list AUROC {synth['off_list_auroc']:.3f}"
    )
    plan = (REPO / "docs/plan.md").read_text()
    status = (REPO / "docs/superpowers/plans/milestones.md").read_text()
    for doc in (plan, status):
        assert bar in doc
    assert f"probes {probes['right']} of {probes['rows']} right" in plan
    assert f"probes {probes['right']}/{probes['rows']}" in status
    assert f"Bitext val accuracy {m['bitext_val']['accuracy']:.1%}" in plan


BAD_TRAIN_FILES = ("synthetic_test.csv", "bitext_test.csv", "../processed/bitext_train.csv")


@pytest.mark.parametrize("name", BAD_TRAIN_FILES)
def test_a_train_file_outside_the_list_is_refused_before_any_read(name, tmp_path, monkeypatch):
    def no_read(*args, **kwargs):
        raise AssertionError("a file was read")

    monkeypatch.setattr(pd, "read_csv", no_read)
    with pytest.raises(ValueError, match="train file"):
        check_train_file(name)
    with pytest.raises(ValueError, match="train file"):
        run(tmp_path, train_file=name)


def test_the_default_run_records_its_training_file(result):
    train = pd.read_csv(PROCESSED / "bitext_train.csv", dtype=str, keep_default_na=False)
    assert list(result.metrics)[:3] == ["settings", "train_file", "train_rows"]
    assert result.metrics["train_file"] == "bitext_train.csv"
    assert result.metrics["train_rows"] == len(train)


def test_a_run_on_the_combined_file_trains_on_it_and_records_it(only_inputs, tmp_path):
    for name in INPUT_FILES:
        shutil.copy(only_inputs / name, tmp_path / name)
    train = pd.read_csv(tmp_path / "bitext_train.csv", dtype=str, keep_default_na=False)
    added = pd.DataFrame({"text": ["zzvaried one", "zzvaried two"], "intent": "book_hotel"})
    pd.concat([train, added]).to_csv(tmp_path / "bitext_varied_train.csv", index=False)
    (tmp_path / "bitext_train.csv").unlink()  # the run must not need the default file

    out = run(tmp_path, train_file="bitext_varied_train.csv")
    assert out.metrics["train_file"] == "bitext_varied_train.csv"
    assert out.metrics["train_rows"] == len(train) + 2
    assert "zzvaried" in out.model.named_steps["features"].vocabulary_


def test_a_custom_name_writes_only_files_with_that_name(result, tmp_path):
    paths = write_outputs(result, tmp_path, name="baseline_varied")
    expected = ["baseline_varied_metrics.json", "baseline_varied_predictions_val.csv"]
    assert [p.name for p in paths] == expected
    assert sorted(p.name for p in tmp_path.iterdir()) == expected


def _script(processed: Path, out: Path, *extra: str) -> subprocess.CompletedProcess:
    args = [sys.executable, SCRIPT, "--processed-dir", processed, "--out-dir", out, *extra]
    return subprocess.run(args, capture_output=True, text=True)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--train-file", "bitext_varied_train.csv"), "overwrite"),
        (("--train-file", "bitext_varied_train.csv", "--name", "baseline"), "overwrite"),
        (("--name", "../baseline"), "[a-z0-9_]+"),
        (("--name", "Baseline"), "[a-z0-9_]+"),
        (("--name", ""), "[a-z0-9_]+"),
    ],
)
def test_the_script_guard_exits_2_and_writes_nothing(only_inputs, tmp_path, extra, message):
    # The combined file exists, so without the guard the run would go through and write.
    processed = tmp_path / "processed"
    shutil.copytree(only_inputs, processed)
    shutil.copy(processed / "bitext_train.csv", processed / "bitext_varied_train.csv")
    done = _script(processed, tmp_path / "out", *extra)
    assert done.returncode == 2, done.stdout + done.stderr
    assert message in done.stderr
    assert not (tmp_path / "out").exists()


def test_the_script_passes_train_file_and_name_through(only_inputs, tmp_path):
    processed = tmp_path / "processed"
    shutil.copytree(only_inputs, processed)
    (processed / "bitext_train.csv").rename(processed / "bitext_varied_train.csv")
    extra = ("--train-file", "bitext_varied_train.csv", "--name", "baseline_varied")
    done = _script(processed, tmp_path / "out", *extra)
    assert done.returncode == 0, done.stderr
    saved = json.loads((tmp_path / "out/baseline_varied_metrics.json").read_text())
    assert saved["train_file"] == "bitext_varied_train.csv"
    assert len(list((tmp_path / "out").iterdir())) == 2


@pytest.mark.parametrize(
    ("name", "train_file"),
    [
        ("baseline", "bitext_varied_train.csv"),
        ("distilbert", "bitext_train.csv"),
        ("distilbert_x", "bitext_train.csv"),
        ("distilbert_varied", "bitext_varied_train.csv"),
        ("baseline_varied", "bitext_train.csv"),
    ],
)
def test_the_script_refuses_a_reserved_name(only_inputs, tmp_path, name, train_file):
    processed = tmp_path / "processed"
    shutil.copytree(only_inputs, processed)
    shutil.copy(processed / "bitext_train.csv", processed / "bitext_varied_train.csv")
    done = _script(processed, tmp_path / "out", "--train-file", train_file, "--name", name)
    assert done.returncode == 2, done.stdout + done.stderr
    assert "--name" in done.stderr
    assert not (tmp_path / "out").exists()
