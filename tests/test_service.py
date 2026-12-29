"""Tests for the M5-B2 service: model loading and inference."""

import json
import shutil
import subprocess
import time
import tomllib
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hotel_router.model_loader import ModelInference
from hotel_router.service import create_app
from hotel_router.validation import validate_message

ROOT = Path(__file__).resolve().parents[1]
ONNX = ROOT / "models" / "onnx" / "distilbert_varied_seed42.onnx"
TEMPERATURE_FILE = ROOT / "results" / "distilbert_temperature_scaling.json"

needs_model = pytest.mark.skipif(not ONNX.is_file(), reason="models/ is not in git")


def _temperature() -> float:
    return json.loads(TEMPERATURE_FILE.read_text())["temperature"]


@needs_model
def test_model_load():
    model = ModelInference(str(ONNX), _temperature())
    assert model.session is not None
    assert isinstance(model.temperature, float)
    assert len(model.intents) == 23


@needs_model
def test_inference_deterministic():
    model = ModelInference(str(ONNX), _temperature())
    first = model.predict("I need to book a hotel room")
    second = model.predict("I need to book a hotel room")
    assert first == second
    assert first[0] in model.intents
    assert 0.0 < first[1] <= 1.0


@needs_model
def test_temperature_scaling_matches_m5b1():
    """Confidence equals the M5-B1 scaled CSV: guards the temperature division without Docker."""
    rows = pd.read_csv(ROOT / "results" / "distilbert_varied_predictions_val_scaled.csv").head(10)
    model = ModelInference(str(ONNX), _temperature())
    for text, confidence in zip(rows["text"], rows["confidence"], strict=True):
        _, got, _ = model.predict_timed(text)
        assert got == pytest.approx(confidence, abs=0.001)


@needs_model
@pytest.mark.parametrize(
    "text, message", [("", "empty"), ("   ", "empty"), ("a" * 10001, "exceeds maximum length")]
)
def test_predict_rejects_bad_text(text, message):
    model = ModelInference(str(ONNX), _temperature())
    with pytest.raises(ValueError, match=message):
        model.predict(text)


@needs_model
def test_latency_reported():
    model = ModelInference(str(ONNX), _temperature())
    texts = [f"I want to book room number {i} for tonight" for i in range(10)]
    model.predict(texts[0])  # warm-up, not timed
    for text in texts:
        result = model.predict_timed(text)
        assert len(result) == 3
        intent, confidence, latency_ms = result
        assert intent in model.intents
        assert 0.0 < confidence <= 1.0
        assert isinstance(latency_ms, float)
        assert 0.0 < latency_ms < 100.0


def test_validate_empty():
    with pytest.raises(ValueError, match="^message cannot be empty$"):
        validate_message("")


def test_validate_whitespace_only():
    with pytest.raises(ValueError, match="empty"):
        validate_message("   ")


def test_validate_oversized():
    with pytest.raises(ValueError, match="^message exceeds maximum length of 10000$"):
        validate_message("a" * 10001)


def test_validate_valid():
    assert validate_message("I need to book a room") is None
    assert validate_message("a" * 10000) is None  # exactly at the limit


def test_validate_invalid_utf8_handled():
    text = b"book a room \xff\xfe please".decode("utf-8", errors="replace")
    assert validate_message(text) is None


@pytest.fixture
def client():
    with TestClient(create_app(str(ONNX), str(TEMPERATURE_FILE))) as test_client:
        yield test_client


@needs_model
def test_endpoint_valid(client):
    response = client.post("/predict", json={"message": "I want to book"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"intent", "confidence", "latency_ms"}
    assert isinstance(body["intent"], str)
    assert 0.0 < body["confidence"] <= 1.0


@needs_model
def test_health_endpoint_ready(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


@needs_model
def test_endpoint_empty(client):
    response = client.post("/predict", json={"message": ""})
    assert response.status_code == 400
    assert response.json() == {"error": "message cannot be empty"}


@needs_model
def test_endpoint_oversized(client):
    response = client.post("/predict", json={"message": "a" * 10001})
    assert response.status_code == 400
    assert "error" in response.json()


@needs_model
def test_endpoint_missing_field(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422


needs_docker = pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")


@pytest.fixture(scope="module")
def service_image():
    """Build the working tree under its own tag, so no test can pass on an older image."""
    tag = f"hotel-router-test:{uuid.uuid4().hex[:8]}"
    subprocess.run(["docker", "build", "-q", "-t", tag, str(ROOT)], check=True, capture_output=True)
    yield tag
    subprocess.run(["docker", "rmi", tag], capture_output=True)


def test_image_pins_match_uv_lock():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock["package"] if "version" in p}
    pins = dict(x.split("==") for x in (ROOT / "requirements-service.txt").read_text().split())
    assert {"torch", "transformers", "tokenizers", "onnxruntime"} <= set(pins)
    assert pins == {name: locked[name] for name in pins}


@needs_docker
def test_image_holds_no_data_or_keys(service_image):
    script = "find /app -type f; echo ---; env | cut -d= -f1"
    out = subprocess.run(
        ["docker", "run", "--rm", service_image, "sh", "-c", script],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    files, env_names = (part.split() for part in out.split("---"))
    assert [f for f in files if not f.endswith(".py")] == [
        "/app/results/distilbert_temperature_scaling.json"
    ]
    # GPG_KEY is the public id of the Python release key, set by the official base image.
    assert set(env_names) <= set(
        "GPG_KEY HOME HOSTNAME LANG PATH PWD PYTHONPATH PYTHONUNBUFFERED "
        "PYTHON_SHA256 PYTHON_VERSION".split()
    )


@needs_model
@needs_docker
def test_280_messages_full_integration(tmp_path, service_image):
    """The Docker image gives the M5-B1 intent on 280 of 280 val messages, with latency each."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "verify_m5_b2", ROOT / "scripts" / "verify_m5_b2.py"
    )
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)

    result = verify.run_verification(tmp_path / "latency.json", image=service_image)

    assert result["total"] == 280
    assert result["intent_matches"] == 280
    assert result["max_confidence_diff"] <= 0.001
    assert result["latencies_reported"] == 280
    assert result["published_on"] == "127.0.0.1"
    saved = json.loads((tmp_path / "latency.json").read_text())
    assert {"median_ms", "p95_ms", "min_ms", "max_ms", "mean_ms"} <= set(saved)


def _exec_http(container: str, method: str, path: str, body: dict | None = None):
    """Call the service from inside the container; return (status, response text)."""
    script = (
        "import sys, json, urllib.request, urllib.error\n"
        "method, path, body = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "data = body.encode() if body else None\n"
        "req = urllib.request.Request('http://127.0.0.1:8000' + path, data=data, method=method,\n"
        "    headers={'Content-Type': 'application/json'})\n"
        "try:\n"
        "    r = urllib.request.urlopen(req, timeout=10)\n"
        "    print(r.status, r.read().decode())\n"
        "except urllib.error.HTTPError as e:\n"
        "    print(e.code, e.read().decode())\n"
    )
    done = subprocess.run(
        ["docker", "exec", container, "python", "-c", script, method, path]
        + [json.dumps(body) if body is not None else ""],
        capture_output=True,
        text=True,
        timeout=60,
    )
    status, _, text = done.stdout.strip().partition(" ")
    return int(status), text


@pytest.fixture(scope="module")
def offline_container(service_image):
    """Start the service image with no network at all; remove it afterwards."""
    name = f"hotel-router-offline-{uuid.uuid4().hex[:8]}"
    subprocess.run(
        [
            "docker", "run", "-d", "--network", "none", "--name", name,
            "-v", f"{ROOT / 'models'}:/app/models:ro", service_image,
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    try:
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                if _exec_http(name, "GET", "/health")[0] == 200:
                    break
            except (ValueError, subprocess.SubprocessError):
                pass
            time.sleep(2)
        else:
            raise RuntimeError("service did not become healthy in time")
        yield name
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


@needs_model
@needs_docker
def test_offline_with_network_none(offline_container):
    """With --network none the service still answers /health and /predict with 200."""
    status, _ = _exec_http(offline_container, "GET", "/health")
    assert status == 200

    status, text = _exec_http(
        offline_container, "POST", "/predict", {"message": "I need to book a room"}
    )
    assert status == 200
    assert {"intent", "confidence", "latency_ms"} <= set(json.loads(text))


@needs_model
@needs_docker
def test_no_message_in_logs(offline_container):
    """A guest message never reaches the container logs, on success or on error paths."""
    sentinel = "SENTINEL_TEST_MESSAGE_12345"

    ok, _ = _exec_http(offline_container, "POST", "/predict", {"message": sentinel})
    too_long, _ = _exec_http(
        offline_container, "POST", "/predict", {"message": sentinel + "a" * 10_000}
    )
    bad_field, _ = _exec_http(offline_container, "POST", "/predict", {"text": sentinel})
    assert (ok, too_long, bad_field) == (200, 400, 422)

    logs = subprocess.run(
        ["docker", "logs", offline_container], capture_output=True, text=True, check=True
    )
    combined = logs.stdout + logs.stderr
    assert combined.strip(), "logs are empty: the check proves nothing"
    assert sentinel not in combined
