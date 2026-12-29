"""M5 B2: build the Docker image, run it, send the 280 val messages and compare with M5-B1.

Usage: uv run python scripts/verify_m5_b2.py
Writes results/m5_b2_service_latency.json (M5-B1 owns results/m5_latency.json; not overwritten).
Exits 0 only when all 280 intents match. Message text is never printed.
"""

import csv
import json
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "hotel-router-service:latest"
VAL_CSV = ROOT / "data" / "processed" / "synthetic_val.csv"
EXPECTED_CSV = ROOT / "results" / "distilbert_varied_predictions_val_scaled.csv"
OUTPUT = ROOT / "results" / "m5_b2_service_latency.json"
CONFIDENCE_TOLERANCE = 0.001
WARMUP_MESSAGES = 10


def load_cases() -> list[dict]:
    """The 280 val messages with the M5-B1 intent and confidence for each (same row order)."""
    with open(VAL_CSV, newline="") as f:
        texts = [row["text"] for row in csv.DictReader(f)]
    with open(EXPECTED_CSV, newline="") as f:
        expected = list(csv.DictReader(f))
    assert [r["text"] for r in expected] == texts, "val CSV and M5-B1 predictions are out of step"
    return [
        {"text": r["text"], "intent": r["predicted"], "confidence": float(r["confidence"])}
        for r in expected
    ]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(url: str, message: str) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps({"message": message}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _wait_healthy(port: int, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(1)
    raise RuntimeError("service did not become healthy in time")


def _stats(latencies: list[float]) -> dict:
    a = np.array(latencies)
    return {
        "median_ms": round(float(np.median(a)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "min_ms": round(float(a.min()), 3),
        "max_ms": round(float(a.max()), 3),
        "mean_ms": round(float(a.mean()), 3),
    }


def run_verification(output: Path = OUTPUT, image: str | None = None) -> dict:
    """Build the working tree (unless a built `image` is given), then run every check on it."""
    cases = load_cases()
    if image is None:
        image = IMAGE
        subprocess.run(["docker", "build", "-t", image, str(ROOT)], check=True)
    port = _free_port()
    container = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "-p",
            f"127.0.0.1:{port}:8000",
            "-v",
            f"{ROOT / 'models'}:/app/models:ro",
            image,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    try:
        published = subprocess.check_output(["docker", "port", container], text=True)
        _wait_healthy(port)
        url = f"http://127.0.0.1:{port}/predict"
        for case in cases[:WARMUP_MESSAGES]:
            _post(url, case["text"])
        matches, diffs, latencies = 0, [], []
        for case in cases:
            body = _post(url, case["text"])
            matches += body["intent"] == case["intent"]
            diffs.append(abs(body["confidence"] - case["confidence"]))
            if body.get("latency_ms") is not None:
                latencies.append(body["latency_ms"])
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    result = {
        "total": len(cases),
        "intent_matches": matches,
        "max_confidence_diff": max(diffs),
        "latencies_reported": len(latencies),
        "published_on": published.split("->")[1].strip().rsplit(":", 1)[0],
    }
    stats = _stats(latencies)
    output.write_text(
        json.dumps(
            {
                **stats,
                "timed_messages": len(cases),
                "warmup_messages": WARMUP_MESSAGES,
                "measures": "tokenizer + model inside the container, without HTTP",
                "host": f"{platform.system()} {platform.machine()}, Docker",
                "threads": "onnxruntime default",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return {**result, **stats}


def main() -> int:
    r = run_verification()
    print(
        f"{r['intent_matches']} of {r['total']} intents match. "
        f"Max confidence diff: {r['max_confidence_diff']:.6f}. "
        f"Median latency: {r['median_ms']} ms, p95: {r['p95_ms']} ms."
    )
    ok = r["intent_matches"] == r["total"] and r["max_confidence_diff"] <= CONFIDENCE_TOLERANCE
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
