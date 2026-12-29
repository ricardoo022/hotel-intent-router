"""M5 B1 end to end: export the ONNX model, time it twice, check the fixed fields."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models" / "distilbert_varied_seed42"
ONNX_NAME = "distilbert_varied_seed42.onnx"
FIXED_FIELDS = [
    "onnx_path",
    "model_size_mb",
    "val_data_rows",
    "warmup_runs",
    "threads",
    "total_texts",
    "original_model_size_mb",
    "machine",
    "timed_messages",
]

pytestmark = pytest.mark.skipif(not CHECKPOINT.is_dir(), reason="M4 checkpoint not present")


def _run(*args: str) -> str:
    done = subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_export_and_timing_deterministic(tmp_path):
    onnx_dir = tmp_path / "onnx"
    onnx_path = onnx_dir / ONNX_NAME

    export_out = _run(
        "scripts/18_export_onnx.py",
        "--output-dir",
        str(onnx_dir),
        "--check-output",
        str(tmp_path / "check.json"),
    )
    assert "280/280 match" in export_out
    assert onnx_path.is_file()

    first_json, second_json = tmp_path / "first.json", tmp_path / "second.json"
    _run("scripts/19_time_model.py", "--onnx", str(onnx_path), "--output", str(first_json))
    _run("scripts/19_time_model.py", "--onnx", str(onnx_path), "--output", str(second_json))
    first = json.loads(first_json.read_text())
    second = json.loads(second_json.read_text())

    assert first.keys() == second.keys()
    for field in FIXED_FIELDS:
        assert first[field] == second[field], field
    assert first["threads"] == 1
    assert first["val_data_rows"] == 280
    assert first["p95_ms"] < 20  # the plan target
