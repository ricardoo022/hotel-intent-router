"""Per-message ONNX inference latency on CPU (M5 B1)."""

import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hotel_router.model_utils import DEFAULT_CHECKPOINT, load_onnx_model, run_onnx_inference

WARMUP_RUNS = 3
THREADS = 1


def measure_latency(
    onnx_session, texts: list[str], intent_labels: list[str], warmup_runs: int = WARMUP_RUNS
) -> dict:
    """Wall-clock milliseconds per message (one message per call), after a warm-up.

    Raises ValueError for an empty list. With fewer than 20 messages the 95th percentile is
    just the interpolated value np.percentile gives, never above the max.
    """
    texts = list(texts)
    if not texts:
        raise ValueError("Cannot measure latency on an empty list of texts")
    for text in texts[:1] * warmup_runs:
        run_onnx_inference(onnx_session, [text], intent_labels)
    times_ms = []
    for text in texts:
        start = time.perf_counter()
        run_onnx_inference(onnx_session, [text], intent_labels)
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "min_ms": float(np.min(times_ms)),
        "max_ms": float(np.max(times_ms)),
        "mean_ms": float(np.mean(times_ms)),
        "total_texts": len(times_ms),
    }


def machine_description() -> str:
    """CPU architecture plus the CPU name (sysctl on macOS, platform.processor() elsewhere)."""
    name = ""
    if platform.system() == "Darwin":
        try:
            name = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            name = ""
    name = name or platform.processor()
    return f"{platform.machine()} {name}".strip()


ROOT = Path(__file__).resolve().parents[2]


def report_path(path: str) -> str:
    """Repo-relative when the file is inside the repo, else as given."""
    try:
        return Path(os.path.normpath(Path(path).absolute())).relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def generate_latency_report(
    onnx_path: str, val_csv: str, output_json: str, model_size_mb: float
) -> None:
    """Measure latency on the validation messages and write the JSON report."""
    from hotel_router.labels import INTENTS

    session = load_onnx_model(onnx_path, num_threads=THREADS)  # raises FileNotFoundError if missing
    texts = pd.read_csv(val_csv)["text"].tolist()
    timing = measure_latency(session, texts, INTENTS, WARMUP_RUNS)
    report = {
        "onnx_path": report_path(onnx_path),
        "model_size_mb": round(float(model_size_mb), 3),
        "original_model_size_mb": round(
            os.path.getsize(DEFAULT_CHECKPOINT / "model.safetensors") / 1e6, 3
        ),
        "machine": machine_description(),
        "val_data_rows": len(texts),
        "warmup_runs": WARMUP_RUNS,
        "threads": THREADS,
        "timed_messages": timing["total_texts"],
        **{k: round(v, 3) if isinstance(v, float) else v for k, v in timing.items()},
    }
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
