"""M4 E1: metrics from the CSV files. Hand-made frames with hand-counted answers."""

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_testrun import dirs, local, reply, run_dirs  # noqa: F401
from test_testrun import script as scorer

from hotel_router import testmetrics
from hotel_router.labels import INTENTS

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("metrics17", ROOT / "scripts/17_test_metrics.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

# text, gold, set, shortcut, distil, base, conf, raw, base_conf, near, off_list_kind
ROWS = [
    ("a1", "book_hotel", "synthetic_test", "", "book_hotel", "check_in", 0.9, 0.8, 0.9, True, ""),
    ("a2", "check_in", "synthetic_test", "", "check_in", "check_in", 0.8, 0.7, 0.8, False, ""),
    ("a3", "invoices", "synthetic_test", "", "get_refund", "invoices", 0.3, 0.2, 0.5, False, ""),
    ("a4", "check_menu", "synthetic_test", "", "check_menu", "check_in", 0.7, 0.6, 0.6, False, ""),
    ("o1", "", "synthetic_test", "", "change_hotel_reservation", "check_in", 0.95, 0.9, 0.01,
     True, "housekeeping"),
    ("o2", "", "synthetic_test", "", "cancel_hotel_reservation", "cancel_hotel_reservation", 0.2,
     0.1, 0.2, False, "noise"),
    ("o3", "", "synthetic_test", "", "check_menu", "change_hotel_reservation", 0.9, 0.8, 0.9,
     False, "noise"),
    ("p1", "check_menu", "synthetic_test_probes", "menu", "check_menu", "check_in", 0.9, 0.8, 0.9,
     False, ""),
    ("b1", "check_in", "bitext_test", "", "check_in", "check_in", 0.9, 0.8, 0.9, False, ""),
    ("b2", "check_out", "bitext_test", "", "check_in", "check_out", 0.9, 0.8, 0.9, False, ""),
]  # fmt: skip
NAMES = ["text", "gold", "set", "shortcut", "d", "b", "conf", "raw", "bconf", "near", "kind"]
LLM = ["book_hotel", "", "invoices", "check_menu"]


def frames():
    rows = pd.DataFrame(ROWS, columns=NAMES)
    distil, extra = [], []
    for seed in (42, 43, 44, 45, 46):
        d = rows[["text", "gold", "d", "conf", "set", "shortcut"]].rename(
            columns={"d": "predicted", "conf": "confidence"}
        )
        d = d.assign(seed=seed)
        if seed == 43:
            d.loc[0, "predicted"] = "check_in"
        distil.append(d)
        extra.append(
            pd.DataFrame(
                {
                    "set": rows["set"],
                    "row": range(len(rows)),
                    "seed": seed,
                    "confidence_raw": rows["raw"],
                    "near": rows["near"],
                    "off_list_kind": rows["kind"],
                }
            )
        )
    base = rows[["text", "gold", "b", "bconf", "set", "shortcut"]].rename(
        columns={"b": "predicted", "bconf": "confidence"}
    )
    llm = pd.DataFrame(
        {
            "text": rows["text"][:4],
            "gold": rows["gold"][:4],
            "predicted": LLM,
            "confidence": "",
            "set": "synthetic_test",
            "cost_usd": ["0.001", "", "0.001", "0.002"],
            "response_seconds": [1.0, 2.0, 3.0, 4.0],
            "input_tokens": ["10", "", "10", "10"],
            "output_tokens": ["2", "", "2", "2"],
            "total_tokens": ["12", "", "12", "12"],
            "tries": [1, 2, 1, 1],
        }
    ).iloc[::-1]  # the join is by (set, text), not by position
    calibration = {
        str(s): {"temperature": 1.2, "threshold": 0.99 if s == 43 else 0.5}
        for s in (42, 43, 44, 45, 46)
    }
    distil, extra = pd.concat(distil), pd.concat(extra)
    return distil, base.assign(seed=42), llm, extra, calibration


@pytest.fixture(autouse=True)
def few_resamples(monkeypatch):
    fake = dataclasses.replace(testmetrics.frozen, bootstrap_resamples=50)
    monkeypatch.setattr(testmetrics, "frozen", fake)


@pytest.fixture
def result():
    return testmetrics.compute_metrics(*frames())


def test_headline_ignores_off_list_and_probes(result):
    head = result["headline"]
    assert {s: (head[s]["rows"], head[s]["accuracy"]) for s in head} == {
        "distilbert": (4, 0.75),
        "baseline": (4, 0.5),
        "llm": (4, 0.75),
    }
    # book_hotel, check_in, check_menu are right, so 3 of the 23 intents score 1
    assert head["distilbert"]["macro_f1"] == round(3 / 23, 4)
    assert head["distilbert"]["f1_per_intent"]["invoices"] == 0.0
    low, high = head["distilbert"]["accuracy_ci95"]
    assert 0 <= low <= 0.75 <= high <= 1


def test_groups_cover_all_23_intents_once(result):
    listed = [i for intents in testmetrics.GROUPS.values() for i in intents]
    assert len(testmetrics.GROUPS) == 6
    assert sorted(listed) == sorted(INTENTS)
    # get_refund for invoices is the right group; the invalid LLM answer is in no group
    assert result["groups"]["distilbert"]["accuracy"] == 1.0
    assert result["groups"]["distilbert"]["macro_f1"] == round(4 / 6, 4)
    assert result["groups"]["baseline"]["accuracy"] == 0.5
    assert result["groups"]["llm"]["accuracy"] == 0.75


def test_near_split_counts_add_to_430(result):
    near, far = result["near_split"]["near"], result["near_split"]["not_near"]
    assert (near["rows"], far["rows"]) == (1, 3)
    assert near["rows"] + far["rows"] == result["headline"]["distilbert"]["rows"]
    assert near["distilbert"] == {"accuracy": 1.0, "macro_f1": 1.0}
    assert far["distilbert"]["accuracy"] == round(2 / 3, 4)
    assert far["llm"]["accuracy"] == round(2 / 3, 4)


def test_empty_near_side_has_null_scores():
    distil, base, llm, extra, calibration = frames()
    out = testmetrics.compute_metrics(distil, base, llm, extra.assign(near=False), calibration)
    near = out["near_split"]["near"]
    assert near["rows"] == 0
    assert near["distilbert"] == {"accuracy": None, "macro_f1": None}


def test_off_list_counts(result):
    distil, base = result["off_list"]["distilbert"], result["off_list"]["baseline"]
    assert (distil["rows"], distil["off_list_rows"]) == (7, 3)
    assert (distil["off_list_caught"], distil["off_list_missed"]) == (1, 2)
    assert distil["off_list_caught_pct"] == round(100 / 3, 4)
    assert distil["in_list_to_reception_pct"] == 25.0
    assert distil["kept_as_change_or_cancel"] == {"housekeeping": 1}
    # o2 sits at .2, between the two frozen thresholds: only the baseline's own one keeps it
    assert base["threshold"] == testmetrics.frozen.baseline_threshold
    assert distil["threshold"] == testmetrics.frozen.distilbert_threshold
    assert base["off_list_caught"] == 1
    assert base["in_list_to_reception_pct"] == 0.0
    assert base["kept_as_change_or_cancel"] == {"noise": 2}
    # off-list .95 .2 .9 is below 0, 4 and 0.5 (a tie) of in-list .9 .8 .3 .7
    assert distil["auroc"] == 4.5 / 12
    assert "llm" not in result["off_list"]


def test_llm_gap_is_llm_minus_distilbert():
    distil, base, llm, extra, calibration = frames()
    out = testmetrics.compute_metrics(
        distil, base, llm.assign(predicted=llm["gold"]), extra, calibration
    )
    # the LLM gets 4 of 23 intents right and DistilBERT 3
    assert out["comparisons"]["llm_minus_distilbert"]["macro_f1_points"] == round(100 / 23, 2)


def test_off_list_row_at_the_threshold_is_kept():
    distil, base, llm, extra, calibration = frames()
    distil.loc[distil["text"] == "o1", "confidence"] = testmetrics.frozen.distilbert_threshold
    out = testmetrics.compute_metrics(distil, base, llm, extra, calibration)
    assert out["off_list"]["distilbert"]["kept_as_change_or_cancel"] == {"housekeeping": 1}


def test_calibration_ci_is_on_the_change():
    distil, base, llm, extra, calibration = frames()
    same = extra.assign(confidence_raw=distil["confidence"].to_numpy())
    out = testmetrics.compute_metrics(distil, base, llm, same, calibration)
    # no change in any resample, so the interval of after minus before is exactly zero
    assert out["calibration"]["equal_mass_10"]["ci95"] == [0.0, 0.0]


def test_off_list_catch_rate_has_an_interval(result):
    block = result["off_list"]["distilbert"]
    low, high = block["off_list_caught_ci95"]
    assert low < block["off_list_caught_pct"] < high


def test_ece_uses_raw_for_before(result):
    block = result["calibration"]["equal_mass_10"]
    assert block["before"]["ece"] == 0.275
    assert block["after"]["ece"] == 0.225
    assert block["after_minus_before"] == -0.05
    assert len(block["after"]["bins"]) == 10
    assert len(result["calibration"]["equal_width_15"]["before"]["bins"]) == 15


def test_seed_summary_mean_and_sd(result):
    seeds = result["seeds"]
    assert seeds["per_seed"]["43"]["accuracy"] == 0.5
    assert seeds["per_seed"]["42"]["threshold"] == testmetrics.frozen.distilbert_threshold
    assert seeds["per_seed"]["43"]["threshold"] == 0.99
    assert seeds["per_seed"]["43"]["off_list_caught_pct"] == 100.0
    assert seeds["mean"]["accuracy"] == 0.7
    assert seeds["sd"]["accuracy"] == round(float(np.std([0.75, 0.5, 0.75, 0.75, 0.75], ddof=1)), 4)


def test_other_blocks(result):
    test = result["comparisons"]["distilbert_vs_baseline"]
    assert (test["only_distilbert_right"], test["only_baseline_right"]) == (2, 1)
    assert test["p_value"] == 1.0
    # LLM and DistilBERT both get 3 of 23 intents fully right
    gap = result["comparisons"]["llm_minus_distilbert"]
    assert (gap["macro_f1_points"], gap["band"]) == (0.0, "pass")
    assert result["probes"]["distilbert"] == {"menu": {"right": 1, "wrong": 0}}
    assert result["probes"]["baseline"] == {"menu": {"right": 0, "wrong": 1}}
    assert result["probes"]["llm"] is None
    assert result["per_intent"]["rows"] == 5
    assert result["per_intent"]["distilbert"]["check_menu"] == {"recall": 1.0, "f1": 1.0}
    assert result["bitext_test"]["distilbert"]["accuracy"] == 0.5
    assert result["bitext_test"]["baseline"]["accuracy"] == 1.0
    llm = result["llm"]
    assert (llm["invalid"], llm["tries"], llm["cost_usd"]) == (1, 5, 0.004)
    assert (llm["calls_without_cost"], llm["total_tokens"]) == (1, 36)
    assert (llm["median_seconds"], llm["p95_seconds"]) == (2.5, 3.85)
    assert llm["total_seconds"] == 10.0
    assert len(result["notes"]) == 5


def test_metrics_deterministic(result):
    assert testmetrics.compute_metrics(*frames()) == result
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("change", ["repeated", "missing", "other_gold"])
def test_llm_join_must_be_one_to_one(change):
    distil, base, llm, extra, calibration = frames()
    if change == "repeated":
        llm = pd.concat([llm, llm.iloc[:1]])
    elif change == "missing":
        llm = llm.iloc[1:]
    else:
        llm = llm.assign(gold="check_in")
    with pytest.raises(ValueError, match="LLM"):
        testmetrics.compute_metrics(distil, base, llm, extra, calibration)


@pytest.mark.parametrize("which", ["extra", "base", "extra seed"])
def test_misaligned_files_are_refused(which):
    distil, base, llm, extra, calibration = frames()
    if which == "extra":
        extra = extra.iloc[1:]
    elif which == "extra seed":
        extra = extra.assign(seed=extra["seed"].to_numpy()[::-1])
    else:
        base = base.iloc[::-1]
    with pytest.raises(ValueError):
        testmetrics.compute_metrics(distil, base, llm, extra, calibration)


def test_m4_key_keeps_other_data_report_keys(result):
    report = {"bitext": {"a": 1}, "varied": [2]}
    out = testmetrics.with_m4(report, result, {"rows": {"bitext_test": 2}, "commit": "abc123"})
    assert out["bitext"] == {"a": 1} and out["varied"] == [2]
    assert out["m4"]["scorer_commit"] == "abc123"
    assert out["m4"]["rows"] == {"bitext_test": 2}
    assert out["m4"]["headline"]["distilbert"]["accuracy"] == 0.75
    assert "m4" not in report


def run_metrics(results, out) -> int:
    return script.main(["--results-dir", str(results), "--out-dir", str(out)])


def test_scorer_output_runs_into_metrics(run_dirs, tmp_path, monkeypatch, capsys):  # noqa: F811
    processed, _, results, out, _ = run_dirs
    monkeypatch.setenv("OPENROUTER_API_KEY", "made-up-key")
    assert local(run_dirs) == 0
    opener = lambda request, timeout: __import__("io").BytesIO(json.dumps(reply()).encode())  # noqa: E731
    args = ["llm", "--processed-dir", str(processed), "--out-dir", str(out)]
    assert scorer.main(args, opener=opener, sleep=lambda s: None) == 0
    calibration = json.loads((results / "m4_seed_calibration.json").read_text())
    for entry in calibration.values():
        entry["threshold"] = 0.5
    (out / "m4_seed_calibration.json").write_text(json.dumps(calibration))
    (out / "data_report.json").write_bytes((results / "data_report.json").read_bytes())
    capsys.readouterr()

    assert run_metrics(out, out) == 0
    metrics = json.loads((out / "m4_metrics.json").read_text())
    assert metrics["headline"]["llm"]["accuracy"] == 1.0
    assert metrics["near_split"]["near"]["rows"] == 0
    assert (out / "m4_reliability.png").read_bytes().startswith(b"\x89PNG")
    report = json.loads((out / "data_report.json").read_text())
    assert set(report) == {"bitext", "m4"}
    printed = capsys.readouterr().out
    assert not any(m in printed for m in ("purple kettle", "zebra", "giraffe", "marmalade"))

    again = tmp_path / "again"
    assert run_metrics(out, again) == 0
    for name in ("m4_metrics.json", "m4_reliability.png"):
        assert (again / name).read_bytes() == (out / name).read_bytes()
    assert run_metrics(out, out) == 1  # one test run
    assert "already exists" in capsys.readouterr().out


def test_late_nan_writes_no_output_file(tmp_path, monkeypatch, capsys):
    distil, base, llm_rows, extra, calibration = frames()
    results, out = tmp_path / "results", tmp_path / "out"
    results.mkdir()
    for name, frame in (
        (script.testrun.DISTILBERT_FILE, distil),
        (script.testrun.BASELINE_FILE, base),
        (script.testrun.LLM_FILE, llm_rows),
        (script.testrun.EXTRA_FILE, extra),
    ):
        frame.to_csv(results / name, index=False)
    (results / script.testrun.CALIBRATION_FILE).write_text(json.dumps(calibration))
    (results / script.testrun.RUN_FILE).write_text(json.dumps({"rows": {}, "commit": "abc"}))
    (results / "data_report.json").write_text("{}")
    compute = testmetrics.compute_metrics

    def with_nan(*tables):
        return compute(*tables) | {"late": float("nan")}

    monkeypatch.setattr(testmetrics, "compute_metrics", with_nan)
    assert run_metrics(results, out) == 1
    assert "ValueError" in capsys.readouterr().out
    assert not list(out.glob("*"))

    monkeypatch.setattr(testmetrics, "compute_metrics", compute)
    assert run_metrics(results, out) == 0  # nothing partial blocks the rerun
