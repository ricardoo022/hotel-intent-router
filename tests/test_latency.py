"""Tests for ONNX latency measurement and the latency report (M5 B1 Task 3)."""

import importlib.util
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hotel_router import latency
from hotel_router.labels import INTENTS
from hotel_router.latency import generate_latency_report, measure_latency
from hotel_router.model_utils import load_onnx_model, load_pytorch_model

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "models" / "distilbert_varied_seed42"
VAL_CSV = ROOT / "data" / "processed" / "synthetic_val.csv"

pytestmark = pytest.mark.skipif(not CHECKPOINT.exists(), reason="M4 checkpoint not present")

TIMING_KEYS = {"median_ms", "p95_ms", "min_ms", "max_ms", "mean_ms"}


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory) -> str:
    """A throwaway ONNX export of the checkpoint (the real export is M5 Task 2)."""
    model = load_pytorch_model(str(CHECKPOINT))
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    ids = torch.ones((1, 8), dtype=torch.long)
    torch.onnx.export(
        model,
        (ids, torch.ones_like(ids)),
        str(path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        dynamo=False,
    )
    return str(path)


@pytest.fixture(scope="module")
def session(onnx_path):
    return load_onnx_model(onnx_path)


@pytest.fixture(scope="module")
def val_texts() -> list[str]:
    return pd.read_csv(VAL_CSV)["text"].tolist()


def test_measure_latency_returns_dict(session, val_texts):
    result = measure_latency(session, val_texts[:10], INTENTS)
    assert set(result) == TIMING_KEYS | {"total_texts"}
    assert all(isinstance(v, (int, float)) and v > 0 for v in result.values())
    assert result["total_texts"] == 10


def test_measure_latency_on_280_rows(session, val_texts):
    assert len(val_texts) == 280
    result = measure_latency(session, val_texts, INTENTS)
    assert result["total_texts"] == 280
    assert result["min_ms"] <= result["median_ms"] <= result["p95_ms"] <= result["max_ms"]
    assert result["min_ms"] <= result["mean_ms"] <= result["max_ms"]
    assert result["max_ms"] < 5000  # one row should never take seconds


def test_measure_latency_small_input_and_empty(session, val_texts):
    one = measure_latency(session, val_texts[:1], INTENTS)
    assert one["p95_ms"] == one["max_ms"] == one["min_ms"]
    with pytest.raises(ValueError, match="empty"):
        measure_latency(session, [], INTENTS)


def test_generate_latency_report_creates_json(onnx_path, tmp_path):
    out = tmp_path / "m5_latency.json"
    generate_latency_report(onnx_path, str(VAL_CSV), str(out), 255.5)
    report = json.loads(out.read_text())
    assert {"onnx_path", "model_size_mb", "val_data_rows", "warmup_runs"} <= set(report)
    assert TIMING_KEYS <= set(report)
    assert report["val_data_rows"] == 280
    assert report["warmup_runs"] == 3
    assert report["threads"] == 1
    assert report["model_size_mb"] == 255.5


def test_report_has_sizes_and_machine(onnx_path, tmp_path):
    out = tmp_path / "m5_latency.json"
    generate_latency_report(onnx_path, str(VAL_CSV), str(out), 255.5)
    report = json.loads(out.read_text())
    original = (CHECKPOINT / "model.safetensors").stat().st_size / 1e6
    assert report["original_model_size_mb"] == round(original, 3)
    assert report["machine"].startswith(platform.machine())
    assert len(report["machine"]) > len(platform.machine())
    assert report["timed_messages"] == report["total_texts"] == 280


def test_generate_latency_report_missing_onnx(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_latency_report(
            str(tmp_path / "nope.onnx"), str(VAL_CSV), str(tmp_path / "o.json"), 1.0
        )


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "time_model", ROOT / "scripts" / "19_time_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entry_script_prints_summary_and_exits_zero(onnx_path, tmp_path, capsys):
    out = tmp_path / "m5_latency.json"
    code = _load_script().main(["--onnx", onnx_path, "--output", str(out)])
    printed = capsys.readouterr().out
    assert code == 0
    assert printed.startswith("Latency report: median ")
    assert f"Report saved to {out}" in printed
    assert json.loads(out.read_text())["val_data_rows"] == 280


def test_entry_script_warns_when_p95_over_target(onnx_path, tmp_path, capsys, monkeypatch):
    module = _load_script()
    monkeypatch.setattr(module, "P95_TARGET_MS", 0.0)
    assert module.main(["--onnx", onnx_path, "--output", str(tmp_path / "o.json")]) == 0
    assert "95th percentile reaches the 20 ms target" in capsys.readouterr().out


def test_load_onnx_model_num_threads(onnx_path):
    session = load_onnx_model(onnx_path, num_threads=1)
    options = session.get_session_options()
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1


def test_script_default_onnx_path():
    assert _load_script().ONNX_PATH == ROOT / "models" / "onnx" / "distilbert_varied_seed42.onnx"


def test_report_onnx_path_is_repo_relative(onnx_path, tmp_path, monkeypatch):
    import shutil

    from hotel_router import latency

    repo = tmp_path / "repo"
    inside = repo / "models" / "onnx" / "m.onnx"
    inside.parent.mkdir(parents=True)
    shutil.copy(onnx_path, inside)
    monkeypatch.setattr(latency, "ROOT", repo)

    out = tmp_path / "inside.json"
    generate_latency_report(str(inside), str(VAL_CSV), str(out), 1.0)
    assert json.loads(out.read_text())["onnx_path"] == "models/onnx/m.onnx"

    out2 = tmp_path / "outside.json"
    generate_latency_report(onnx_path, str(VAL_CSV), str(out2), 1.0)
    assert json.loads(out2.read_text())["onnx_path"] == str(onnx_path)


def test_report_path_keeps_symlinked_dir_relative(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "elsewhere"
    (outside / "onnx").mkdir(parents=True)
    (root / "models").symlink_to(outside)
    monkeypatch.setattr(latency, "ROOT", root)
    assert latency.report_path(str(root / "models" / "onnx" / "m.onnx")) == "models/onnx/m.onnx"


def _fake_clock(monkeypatch, durations_ms):
    """perf_counter that makes the i-th timed call last exactly durations_ms[i]."""
    ticks = []
    for d in durations_ms:
        start = (ticks[-1] if ticks else 0.0) + 1.0
        ticks += [start, start + d / 1000.0]
    it = iter(ticks)
    monkeypatch.setattr(latency.time, "perf_counter", lambda: next(it))


def test_measure_latency_median_and_p95_come_from_the_timed_calls(monkeypatch):
    durations = [float(i) for i in range(1, 41)] + [500.0]
    calls = []
    monkeypatch.setattr(latency, "run_onnx_inference", lambda s, t, labels: calls.append(t))
    _fake_clock(monkeypatch, durations)

    result = measure_latency(object(), ["m"] * len(durations), ["a"], warmup_runs=2)

    assert result["p95_ms"] == pytest.approx(np.percentile(durations, 95))
    assert result["median_ms"] == pytest.approx(np.median(durations))
    assert result["p95_ms"] > result["median_ms"]
    assert result["total_texts"] == len(durations)


def test_measure_latency_runs_warmup_untimed(monkeypatch):
    calls = []
    monkeypatch.setattr(latency, "run_onnx_inference", lambda s, t, labels: calls.append(t))
    _fake_clock(monkeypatch, [1.0, 2.0, 3.0])

    result = measure_latency(object(), ["a", "b", "c"], ["x"], warmup_runs=4)

    assert len(calls) == 4 + 3  # 4 warm-up runs, then one timed run per text
    assert result["total_texts"] == 3
    assert result["max_ms"] == pytest.approx(3.0)  # warm-up runs never entered the timings


def test_entry_script_warns_when_p95_is_exactly_the_target(tmp_path, capsys, monkeypatch):
    module = _load_script()

    def fake_report(onnx, val_csv, output, size_mb):
        Path(output).write_text(json.dumps({"median_ms": 5.0, "p95_ms": module.P95_TARGET_MS}))

    monkeypatch.setattr(module, "generate_latency_report", fake_report)
    fake_onnx = tmp_path / "m.onnx"
    fake_onnx.write_bytes(b"x")
    assert module.main(["--onnx", str(fake_onnx), "--output", str(tmp_path / "o.json")]) == 0
    assert "95th percentile reaches the 20 ms target" in capsys.readouterr().out


def test_report_sizes_are_true_megabytes(onnx_path, tmp_path):
    out = tmp_path / "m5_latency.json"
    assert _load_script().main(["--onnx", onnx_path, "--output", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["model_size_mb"] == pytest.approx(os.path.getsize(onnx_path) / 1e6, abs=1e-3)
    original = os.path.getsize(CHECKPOINT / "model.safetensors") / 1e6
    assert report["original_model_size_mb"] == pytest.approx(original, abs=1e-3)
