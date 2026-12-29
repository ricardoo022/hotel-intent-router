"""ONNX export and validation (M5 B1, Task 2): real M4 checkpoint, 280 validation rows."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.model_utils import load_onnx_model, load_pytorch_model
from hotel_router.onnx_export import (
    check_source_model,
    compare_scaled_confidence,
    export_model_to_onnx,
    validate_onnx_matches_pytorch,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models" / "distilbert_varied_seed42"
VAL_CSV = ROOT / "data" / "processed" / "synthetic_val.csv"
ONNX_NAME = "distilbert_varied_seed42.onnx"

pytestmark = pytest.mark.skipif(not CHECKPOINT.is_dir(), reason="M4 checkpoint not present")


@pytest.fixture(scope="module")
def pytorch_model():
    return load_pytorch_model(str(CHECKPOINT), "cpu")


@pytest.fixture(scope="module")
def val():
    df = pd.read_csv(VAL_CSV)
    return df["text"].tolist(), df["intent"].tolist()


@pytest.fixture(scope="module")
def exported(pytorch_model, val, tmp_path_factory):
    out = tmp_path_factory.mktemp("onnx") / "nested" / "out"  # does not exist yet
    info = export_model_to_onnx(pytorch_model, str(CHECKPOINT), str(out), val[0][:1])
    return out, info


def test_export_model_to_onnx_creates_file(exported):
    out, info = exported
    assert (out / ONNX_NAME).is_file()
    assert info["onnx_path"] == str(out / ONNX_NAME)
    config_bytes = (CHECKPOINT / "config.json").read_bytes()
    assert info["checkpoint_hash"] == hashlib.sha256(config_bytes).hexdigest()


def test_export_returns_model_size(exported):
    _, info = exported
    assert isinstance(info["model_size_mb"], float)
    assert info["model_size_mb"] > 0


def test_export_missing_checkpoint_raises(pytorch_model, tmp_path):
    with pytest.raises(FileNotFoundError):
        export_model_to_onnx(pytorch_model, str(tmp_path / "nope"), str(tmp_path), ["hi"])


def test_validate_onnx_matches_pytorch_exact(pytorch_model, exported, val):
    _, info = exported
    result = validate_onnx_matches_pytorch(pytorch_model, info["onnx_path"], val[0], val[1])
    assert result == {"matches": 280, "total": 280, "all_match": True}


def test_entry_script_exports_and_exits_zero(tmp_path):
    script = str(ROOT / "scripts" / "18_export_onnx.py")
    run = subprocess.run(
        [
            sys.executable,
            script,
            "--output-dir",
            str(tmp_path),
            "--check-output",
            str(tmp_path / "check.json"),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stderr[-500:]
    assert (tmp_path / ONNX_NAME).is_file()
    assert "Validation: 280/280 match." in run.stdout

    text = (tmp_path / "check.json").read_text()
    check = json.loads(text)
    assert text == json.dumps(check, indent=2, sort_keys=True) + "\n"
    assert set(check) == {
        "source_model_sha256",
        "onnx_sha256",
        "pytorch_matches",
        "pytorch_total",
        "scaled_same_intent",
        "scaled_rows",
        "max_confidence_diff",
        "rows_over_0_001",
        "temperature",
        "onnx_path",
    }
    assert check["source_model_sha256"] == FROZEN_SHA256
    assert check["onnx_sha256"] == hashlib.sha256((tmp_path / ONNX_NAME).read_bytes()).hexdigest()
    assert (check["pytorch_matches"], check["pytorch_total"]) == (280, 280)
    assert (check["scaled_same_intent"], check["scaled_rows"]) == (280, 280)
    assert check["rows_over_0_001"] == 0
    assert check["temperature"] == _temperature()
    assert check["onnx_path"] == str(tmp_path / ONNX_NAME)  # outside the repo: kept as given


FROZEN_SHA256 = "99b083cc2079d5464fe92ad9648c5ee8dbdbd9e656d98059a28bc60900be950f"


def test_check_source_model_rejects_wrong_hash(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"not the frozen model")
    with pytest.raises(ValueError) as err:
        check_source_model(str(tmp_path), FROZEN_SHA256)
    assert FROZEN_SHA256 in str(err.value)
    assert hashlib.sha256(b"not the frozen model").hexdigest() in str(err.value)


def test_check_source_model_accepts_frozen_hash():
    assert check_source_model(str(CHECKPOINT), FROZEN_SHA256) == FROZEN_SHA256


SCALED_CSV = ROOT / "results" / "distilbert_varied_predictions_val_scaled.csv"
TEMPERATURE_JSON = ROOT / "results" / "distilbert_temperature_scaling.json"


def _temperature() -> float:
    return json.loads(TEMPERATURE_JSON.read_text())["temperature"]


def test_compare_scaled_confidence_matches_m4(exported, val):
    session = load_onnx_model(exported[1]["onnx_path"])
    result = compare_scaled_confidence(session, val[0], str(SCALED_CSV), _temperature())
    assert result["rows"] == 280
    assert result["same_intent"] == 280
    assert result["rows_over_0_001"] == 0


def test_compare_scaled_confidence_flags_drift(exported, val):
    session = load_onnx_model(exported[1]["onnx_path"])
    result = compare_scaled_confidence(session, val[0], str(SCALED_CSV), _temperature() * 2)
    assert result["rows_over_0_001"] > 0


def test_export_size_is_true_megabytes(exported):
    _, info = exported
    assert info["model_size_mb"] == pytest.approx(os.path.getsize(info["onnx_path"]) / 1e6)


def test_two_exports_are_byte_identical(pytorch_model, val, tmp_path):
    paths = []
    for name in ("a", "b"):
        info = export_model_to_onnx(
            pytorch_model, str(CHECKPOINT), str(tmp_path / name), val[0][:1]
        )
        paths.append(Path(info["onnx_path"]))
    digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    assert digests[0] == digests[1]


def test_compare_scaled_confidence_rejects_duplicate_reference_texts(exported, val, tmp_path):
    ref = pd.read_csv(SCALED_CSV, keep_default_na=False)
    dup = pd.concat([ref, ref[ref["set"] == "synthetic_val"].head(1)])
    dup_csv = tmp_path / "dup.csv"
    dup.to_csv(dup_csv, index=False)
    session = load_onnx_model(exported[1]["onnx_path"])
    with pytest.raises(ValueError, match="unique"):
        compare_scaled_confidence(session, val[0], str(dup_csv), _temperature())
