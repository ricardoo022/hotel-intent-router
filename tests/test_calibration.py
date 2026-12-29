import numpy as np
import pytest
import torch

from hotel_router.calibration import (
    brier_score,
    expected_calibration_error,
    fit_temperature,
    keep_threshold,
    scaled_confidence,
    threshold_performance,
)

N_CLASSES = 23


def _logits(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, N_CLASSES, generator=g, dtype=torch.float64) * 3.0


def test_fit_recovers_known_temperature():
    g = torch.Generator().manual_seed(1)
    logits = _logits(4000, seed=2)
    probs = torch.softmax(logits / 2.0, dim=1)
    gold = torch.multinomial(probs, 1, generator=g).squeeze(1)
    fit = fit_temperature(logits, gold)
    assert abs(fit["temperature"] - 2.0) < 0.15
    assert fit["converged"] is True


def test_fit_never_worse_than_t1():
    g = torch.Generator().manual_seed(3)
    logits = _logits(200, seed=4)
    gold = torch.randint(0, N_CLASSES, (200,), generator=g)
    fit = fit_temperature(logits, gold)
    assert fit["nll_after"] <= fit["nll_before"]
    assert len(fit["nll_per_step"]) >= 1


@pytest.mark.parametrize("temperature", [0.5, 1, 3])
def test_scaling_keeps_top_intent(temperature):
    logits = _logits(100, seed=5)
    top, conf = scaled_confidence(logits, temperature)
    assert np.array_equal(top, logits.argmax(dim=1).numpy())
    assert ((conf > 0) & (conf <= 1)).all()


@pytest.mark.parametrize("temperature", [0, -1.0])
def test_scaling_rejects_nonpositive_t(temperature):
    with pytest.raises(ValueError):
        scaled_confidence(_logits(5), temperature)


def test_fit_rejects_empty_or_mismatched():
    with pytest.raises(ValueError):
        fit_temperature(
            torch.empty(0, N_CLASSES, dtype=torch.float64), torch.empty(0, dtype=torch.int64)
        )
    with pytest.raises(ValueError):
        fit_temperature(_logits(5), torch.zeros(4, dtype=torch.int64))


def test_ece_hand_example():
    conf = np.array([0.9, 0.9, 0.6, 0.6])
    correct = np.array([1, 0, 1, 1])
    out = expected_calibration_error(conf, correct, "equal_width_15")
    assert out["ece"] == pytest.approx(0.4)
    assert sum(b["count"] for b in out["bins"]) == 4


def test_ece_equal_mass_230_rows_gives_10_bins_of_23():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.3, 1.0, 230)
    correct = rng.integers(0, 2, 230)
    out = expected_calibration_error(conf, correct, "equal_mass_10")
    assert [b["count"] for b in out["bins"]] == [23] * 10


def test_ece_confidence_one_in_last_bin():
    out = expected_calibration_error(np.array([1.0, 1.0]), np.array([1, 1]), "equal_width_15")
    assert len(out["bins"]) == 15
    assert out["bins"][-1]["count"] == 2
    assert out["bins"][0]["count"] == 0
    assert out["bins"][0]["accuracy"] is None
    assert out["bins"][0]["confidence"] is None
    assert out["ece"] == pytest.approx(0.0)


def test_ece_unknown_scheme_raises():
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([0.5]), np.array([1]), "nope")


def test_brier_hand_example():
    probs = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert brier_score(probs, np.array([0, 1])) == pytest.approx(0.25)


def test_keep_threshold_keeps_219_of_230():
    conf = np.linspace(0.2, 1.0, 230)
    t = keep_threshold(conf)
    assert (conf >= t).sum() == 219
    assert (conf < t).sum() == 11


def test_keep_threshold_ties_keep_more():
    conf = np.array([0.9] * 5 + [0.5] * 5)
    t = keep_threshold(conf, keep=0.3)
    assert t == 0.9
    assert (conf >= t).sum() == 5


def test_keep_threshold_rejects_bad_input():
    with pytest.raises(ValueError):
        keep_threshold(np.array([]))
    with pytest.raises(ValueError):
        keep_threshold(np.array([0.5]), keep=0.0)


def test_threshold_performance_counts():
    conf = np.array([0.9, 0.8, 0.4, 0.95, 0.3, 0.2])
    in_list = np.array([True, True, True, False, False, False])
    correct = np.array([1, 1, 0, 1, 1, 1])
    out = threshold_performance(conf, in_list, correct, 0.5)
    assert out["in_list_kept"] == 2
    assert out["in_list_to_reception"] == 1
    assert out["in_list_to_reception_wrong"] == 1
    assert out["in_list_to_reception_right"] == 0
    assert out["off_list_caught"] == 2
    assert out["off_list_missed"] == 1
    assert out["off_list_caught_pct"] == pytest.approx(200 / 3)
    assert out["in_list_kept_pct"] == pytest.approx(200 / 3)


def test_threshold_performance_keeps_a_row_exactly_at_threshold():
    conf = np.array([0.5, 0.5])
    in_list = np.array([True, False])
    correct = np.array([1, 1])
    out = threshold_performance(conf, in_list, correct, 0.5)
    assert out["in_list_kept"] == 1
    assert out["in_list_to_reception"] == 0
    assert out["off_list_caught"] == 0
    assert out["off_list_missed"] == 1


# ---- Task 3: scripts/14_calibrate.py ----

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from hotel_router.labels import INTENTS  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "scripts/14_calibrate.py"
CONFIG = Path(__file__).resolve().parent.parent / "configs/distilbert_b1.json"
TEST_FILES = ("bitext_test.csv", "synthetic_test.csv", "synthetic_test_probes.csv")
N_IN, N_OFF = 20, 5


def _load_script():
    spec = importlib.util.spec_from_file_location("calibrate_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(monkeypatch):
    module = _load_script()
    return module


def _write_inputs(tmp_path, n_in=N_IN, n_off=N_OFF, seed=7):
    """Tiny val prediction files (synthetic_val rows + 3 ignored bitext_val rows).

    Returns (results_dir, texts, logits, gold) for the synthetic_val rows."""
    rng = np.random.default_rng(seed)
    n = n_in + n_off
    logits = torch.from_numpy(rng.normal(size=(n, N_CLASSES)) * 3.0)
    top = logits.argmax(dim=1).numpy()
    gold = [
        INTENTS[top[i]] if i % 4 else INTENTS[(top[i] + 1) % N_CLASSES] for i in range(n_in)
    ] + [""] * n_off
    probs = torch.softmax(logits, dim=1).max(dim=1).values.numpy()
    texts = [f"message {i}" for i in range(n)]

    def frame(confidence, predicted):
        rows = pd.DataFrame(
            {
                "text": texts,
                "gold": gold,
                "predicted": predicted,
                "confidence": confidence,
                "set": "synthetic_val",
                "shortcut": "",
            }
        )
        extra = pd.DataFrame(
            {
                "text": ["bitext a", "bitext b", "bitext c"],
                "gold": [INTENTS[0]] * 3,
                "predicted": [INTENTS[0]] * 3,
                "confidence": [0.99] * 3,
                "set": "bitext_val",
                "shortcut": "",
            }
        )
        return pd.concat([extra, rows], ignore_index=True)

    results = tmp_path / "results"
    results.mkdir()
    distil = frame(probs, [INTENTS[i] for i in top])
    distil["seed"] = 42
    distil.to_csv(results / "distilbert_varied_predictions_val.csv", index=False)
    base_conf = rng.uniform(0.3, 1.0, size=n)
    base_pred = [g if g and i % 5 else INTENTS[3] for i, g in enumerate(gold)]
    frame(base_conf, base_pred).to_csv(results / "baseline_varied_predictions_val.csv", index=False)
    return results, texts, logits, gold


def _stub_logits(script, monkeypatch, texts, logits):
    def stub(model_dir, texts_in, settings):
        assert list(texts_in) == texts  # only the synthetic_val rows, in file order
        return logits

    monkeypatch.setattr(script, "compute_logits", stub)


@pytest.fixture
def val_data(tmp_path, script, monkeypatch):
    results, texts, logits, gold = _write_inputs(tmp_path)
    _stub_logits(script, monkeypatch, texts, logits)
    return {"results": results, "logits": logits, "gold": gold}


@pytest.fixture
def val_inputs(val_data):
    return val_data["results"]


def _argv(results, out, *extra):
    return [
        "--model-dir", "models/distilbert_varied_seed42", "--config", str(CONFIG),
        "--results-dir", str(results), "--out-dir", str(out), "--control-runs", "10", *extra,
    ]  # fmt: skip


OUTPUT_NAMES = (
    "distilbert_temperature_scaling.json",
    "m4_thresholds.json",
    "distilbert_varied_predictions_val_scaled.csv",
)


def test_script_writes_three_files_with_expected_keys(script, val_inputs, tmp_path, capsys):
    out = tmp_path / "out"
    assert script.main(_argv(val_inputs, out)) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(OUTPUT_NAMES)
    scaling = json.loads((out / OUTPUT_NAMES[0]).read_text())
    assert scaling["fit_rows"] == N_IN
    assert scaling["model"]["dir"] == "distilbert_varied_seed42"
    assert {"temperature", "nll_before", "nll_after", "nll_per_step", "converged"} <= set(scaling)
    assert scaling["agreement_with_committed"] == {"rows_matching": 25, "rows": 25}
    assert set(scaling["ece"]) == {"equal_mass_10", "equal_width_15"}
    assert set(scaling["ece"]["equal_mass_10"]) == {"before", "after"}
    assert set(scaling["brier"]) == {"before", "after"}
    control = scaling["control"]
    assert control["runs"] == 10 and control["seed"] == 42
    assert {"nll_min", "nll_median", "runs_at_or_below_real", "p"} <= set(control)
    thresholds = json.loads((out / OUTPUT_NAMES[1]).read_text())
    assert "rule" in thresholds
    assert {"threshold", "performance", "uncaught_off_list"} <= set(thresholds["distilbert"])
    assert {"threshold", "performance", "off_list_auroc"} == set(thresholds["baseline"])
    perf = thresholds["distilbert"]["performance"]
    assert perf["in_list_kept"] + perf["in_list_to_reception"] == N_IN
    assert perf["off_list_caught"] + perf["off_list_missed"] == N_OFF
    assert len(thresholds["distilbert"]["uncaught_off_list"]) == perf["off_list_missed"]
    summary = capsys.readouterr().out
    assert "T = " in summary and "off-list caught" in summary


def test_script_is_byte_identical_on_rerun(script, val_inputs, tmp_path):
    digests = []
    for name in ("a", "b"):
        out = tmp_path / name
        assert script.main(_argv(val_inputs, out)) == 0
        digests.append(
            {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in OUTPUT_NAMES}
        )
    assert digests[0] == digests[1]


_OPENED: list[str] | None = None  # the audit hook cannot be removed, so it is switched on and off


def _record_opens(event, args):
    if event == "open" and _OPENED is not None:
        _OPENED.append(str(args[0]))


sys.addaudithook(_record_opens)


def test_script_never_opens_test_files(script, val_inputs, tmp_path, monkeypatch):
    """Decoy test files sit beside the inputs; every file the script opens is recorded.

    Blind spots: the audit hook sees Python's `open` only; only decoys beside the inputs
    are checked, not a test file elsewhere on disk.
    """
    global _OPENED
    for name in TEST_FILES:
        (val_inputs / name).write_text("text,gold\ndecoy,book_hotel\n", encoding="utf-8")
    real_read_csv = pd.read_csv

    def guarded(path, *a, **k):
        assert "_test" not in Path(path).name
        return real_read_csv(path, *a, **k)

    monkeypatch.setattr(pd, "read_csv", guarded)
    _OPENED = []
    try:
        assert script.main(_argv(val_inputs, tmp_path / "out")) == 0
        opened = list(_OPENED)
    finally:
        _OPENED = None
    in_folder = [Path(p).name for p in opened if Path(p).parent == val_inputs]
    assert "distilbert_varied_predictions_val.csv" in in_folder  # the recorder sees the inputs
    assert not [name for name in in_folder if "test" in name]


def test_script_exits_1_on_missing_input(script, val_inputs, tmp_path, capsys):
    (val_inputs / "baseline_varied_predictions_val.csv").unlink()
    out = tmp_path / "out"
    assert script.main(_argv(val_inputs, out)) == 1
    assert "baseline_varied_predictions_val.csv" in capsys.readouterr().out
    assert not out.exists()


def test_script_stops_below_99pct_agreement(script, val_inputs, tmp_path, monkeypatch, capsys):
    path = val_inputs / "distilbert_varied_predictions_val.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    mask = frame["set"] == "synthetic_val"
    frame.loc[mask, "predicted"] = INTENTS[0]  # most rows now disagree with the stub logits
    frame.to_csv(path, index=False)
    out = tmp_path / "out"
    assert script.main(_argv(val_inputs, out)) == 1
    assert "agree" in capsys.readouterr().out
    assert not out.exists()


def test_scaled_csv_keeps_order_and_predictions(script, val_inputs, tmp_path):
    out = tmp_path / "out"
    assert script.main(_argv(val_inputs, out)) == 0
    committed = pd.read_csv(
        val_inputs / "distilbert_varied_predictions_val.csv", keep_default_na=False
    )
    committed = committed[committed["set"] == "synthetic_val"].reset_index(drop=True)
    scaled = pd.read_csv(out / OUTPUT_NAMES[2], keep_default_na=False)
    assert list(scaled.columns) == list(committed.columns)
    for column in ("text", "gold", "predicted", "set"):
        assert scaled[column].tolist() == committed[column].tolist()
    assert len(scaled) == N_IN + N_OFF


# ---- Task 5: review fixes ----


def _read(path):
    return json.loads(Path(path).read_text())


def _in_list_subset(data):
    in_list = np.array([g != "" for g in data["gold"]])
    index = {intent: i for i, intent in enumerate(INTENTS)}
    gold_idx = torch.tensor([index[g] for g in data["gold"] if g], dtype=torch.int64)
    return in_list, data["logits"][torch.from_numpy(in_list)], gold_idx


def test_script_fits_t_on_in_list_rows_only(script, val_data, tmp_path):
    out = tmp_path / "out"
    in_list, in_logits, in_gold = _in_list_subset(val_data)
    # off-list rows get huge logits: fitting on them would move T
    val_data["logits"][torch.from_numpy(~in_list)] *= 20.0
    assert script.main(_argv(val_data["results"], out)) == 0
    scaling = _read(out / OUTPUT_NAMES[0])
    expected = fit_temperature(in_logits, in_gold)["temperature"]
    assert scaling["temperature"] == pytest.approx(expected, abs=1e-6)
    assert scaling["fit_rows"] == len(in_gold)


def test_script_baseline_threshold_uses_in_list_rows_only(script, val_data, tmp_path):
    path = val_data["results"] / "baseline_varied_predictions_val.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    off = (frame["set"] == "synthetic_val") & (frame["gold"] == "")
    frame.loc[off, "confidence"] = 0.01  # a threshold over all rows would be dragged to 0.01
    frame.to_csv(path, index=False)
    out = tmp_path / "out"
    assert script.main(_argv(val_data["results"], out)) == 0
    in_conf = frame.loc[(frame["set"] == "synthetic_val") & ~off, "confidence"]
    expected = keep_threshold(in_conf.to_numpy(dtype=np.float64))
    got = _read(out / OUTPUT_NAMES[1])["baseline"]["threshold"]
    assert got == pytest.approx(expected, abs=1e-6)
    assert got > 0.1


def test_ece_equal_mass_ties_keep_input_order():
    conf = np.full(230, 0.4)
    conf[100:130] = 0.7  # a tie block of 30 rows; the last bin starts at sorted position 207
    correct = np.zeros(230)
    correct[100:130] = np.arange(30) % 2  # alternating, so a different tie order changes bins
    out = expected_calibration_error(conf, correct, "equal_mass_10")
    # stable sort: tied rows stay in file order, so the last bin holds file rows 107..129
    assert out["bins"][-1]["accuracy"] == pytest.approx(correct[107:130].mean())
    assert out["bins"][-1]["count"] == 23


@pytest.mark.parametrize("i", range(1, 15))
def test_ece_equal_width_boundary_value(i):
    conf = np.array([np.float64(i) / 15])
    out = expected_calibration_error(conf, np.array([1]), "equal_width_15")
    assert [b["count"] for b in out["bins"]].index(1) == i


def _assert_exit_1_writes_nothing(script, results, tmp_path, capsys, needle):
    out = tmp_path / "out"
    assert script.main(_argv(results, out)) == 1
    assert needle in capsys.readouterr().out
    assert not out.exists()


def test_script_exits_1_on_unknown_gold_label(script, val_inputs, tmp_path, capsys):
    path = val_inputs / "distilbert_varied_predictions_val.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    first = frame.index[(frame["set"] == "synthetic_val") & (frame["gold"] != "")][0]
    frame.loc[first, "gold"] = "not_an_intent"
    frame.to_csv(path, index=False)
    _assert_exit_1_writes_nothing(script, val_inputs, tmp_path, capsys, "not_an_intent")


def test_script_exits_1_on_missing_column(script, val_inputs, tmp_path, capsys):
    path = val_inputs / "distilbert_varied_predictions_val.csv"
    pd.read_csv(path, keep_default_na=False).drop(columns=["set"]).to_csv(path, index=False)
    _assert_exit_1_writes_nothing(script, val_inputs, tmp_path, capsys, "set")


def test_script_exits_1_on_missing_model_dir(script, tmp_path, capsys):
    results, *_ = _write_inputs(tmp_path)  # real compute_logits, no stub
    missing = tmp_path / "no_such_model_dir"
    out = tmp_path / "out"
    argv = _argv(results, out)
    argv[1] = str(missing)
    assert script.main(argv) == 1
    assert str(missing) in capsys.readouterr().out
    assert not out.exists()


def test_script_exits_1_when_fit_does_not_converge(
    script, val_inputs, tmp_path, capsys, monkeypatch
):
    real = script.fit_temperature
    monkeypatch.setattr(script, "fit_temperature", lambda *a: {**real(*a), "converged": False})
    _assert_exit_1_writes_nothing(script, val_inputs, tmp_path, capsys, "converge")


def test_script_exits_1_when_nll_gets_worse(script, val_inputs, tmp_path, capsys, monkeypatch):
    real = script.fit_temperature

    def worse(*a):
        fit = real(*a)
        return {**fit, "nll_after": fit["nll_before"] + 1.0}

    monkeypatch.setattr(script, "fit_temperature", worse)
    _assert_exit_1_writes_nothing(script, val_inputs, tmp_path, capsys, "NLL")


def test_script_exits_1_when_control_fails(script, val_inputs, tmp_path, capsys, monkeypatch):
    real = script.fit_temperature
    calls = []

    def fake(logits, gold):
        calls.append(1)
        fit = real(logits, gold)
        # the first call is the real fit; every later (permuted) call looks better
        return fit if len(calls) == 1 else {**fit, "nll_after": fit["nll_after"] - 100.0}

    monkeypatch.setattr(script, "fit_temperature", fake)
    _assert_exit_1_writes_nothing(script, val_inputs, tmp_path, capsys, "control")


def test_scaled_csv_uses_cpu_prediction_on_disagreement(script, tmp_path, monkeypatch):
    results, texts, logits, _ = _write_inputs(tmp_path, n_in=100, n_off=20)
    _stub_logits(script, monkeypatch, texts, logits)
    path = results / "distilbert_varied_predictions_val.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    row = frame.index[frame["set"] == "synthetic_val"][0]
    cpu_intent = frame.loc[row, "predicted"]
    frame.loc[row, "predicted"] = INTENTS[(INTENTS.index(cpu_intent) + 1) % N_CLASSES]
    frame.to_csv(path, index=False)
    out = tmp_path / "out"
    assert script.main(_argv(results, out)) == 0
    scaled = pd.read_csv(out / OUTPUT_NAMES[2], keep_default_na=False)
    assert scaled.loc[0, "predicted"] == cpu_intent
    scaling = _read(out / OUTPUT_NAMES[0])
    assert scaling["agreement_with_committed"] == {"rows_matching": 119, "rows": 120}


def test_thresholds_report_routing_without_temperature_and_auroc(script, val_data, tmp_path):
    from sklearn.metrics import roc_auc_score

    out = tmp_path / "out"
    assert script.main(_argv(val_data["results"], out)) == 0
    thresholds = _read(out / OUTPUT_NAMES[1])
    scaling = _read(out / OUTPUT_NAMES[0])
    logits, gold = val_data["logits"], np.array(val_data["gold"])
    in_list = gold != ""
    _, raw = scaled_confidence(logits, 1.0)
    _, scaled = scaled_confidence(logits, scaling["temperature"])
    t_raw = keep_threshold(raw[in_list])
    assert thresholds["distilbert"]["threshold_without_temperature"] == pytest.approx(
        t_raw, abs=1e-6
    )
    t_scaled = keep_threshold(scaled[in_list])
    same = bool(((raw >= t_raw) == (scaled >= t_scaled)).all())
    assert thresholds["distilbert"]["same_routing_without_temperature"] is same
    assert thresholds["distilbert"]["off_list_auroc"] == round(
        float(roc_auc_score(~in_list, 1 - scaled)), 4
    )
    base = pd.read_csv(
        val_data["results"] / "baseline_varied_predictions_val.csv", keep_default_na=False
    )
    base = base[base["set"] == "synthetic_val"]
    expected = round(
        float(roc_auc_score(base["gold"] == "", 1 - base["confidence"].to_numpy(dtype=np.float64))),
        4,
    )
    assert thresholds["baseline"]["off_list_auroc"] == expected
    assert "same_routing_without_temperature" not in thresholds["baseline"]
