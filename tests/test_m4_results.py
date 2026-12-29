"""The committed M4 results follow from the committed prediction files.

Script 17 runs as its own process: it prints no message, so a failure here can't either.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hotel_router.frozen import frozen

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def differences(committed, recomputed, path="m4") -> list[str]:
    """The paths where the two differ; floats may differ by rounding noise only."""
    if isinstance(committed, dict) and isinstance(recomputed, dict):
        if committed.keys() != recomputed.keys():
            return [f"{path}: keys"]
        return [
            d for k in committed for d in differences(committed[k], recomputed[k], f"{path}.{k}")
        ]
    if isinstance(committed, list) and isinstance(recomputed, list):
        if len(committed) != len(recomputed):
            return [f"{path}: length"]
        pairs = enumerate(zip(committed, recomputed, strict=True))
        return [d for i, (a, b) in pairs for d in differences(a, b, f"{path}[{i}]")]
    if isinstance(committed, float):
        return [] if recomputed == pytest.approx(committed, rel=1e-9, abs=0) else [path]
    return [] if committed == recomputed else [path]


def test_committed_metrics_recompute_from_the_prediction_files(tmp_path):
    done = subprocess.run(
        [sys.executable, "scripts/17_test_metrics.py", "--out-dir", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert done.returncode == 0, "script 17 failed"
    committed = json.loads((RESULTS / "m4_metrics.json").read_text())
    recomputed = json.loads((tmp_path / "m4_metrics.json").read_text())
    assert differences(committed, recomputed) == []


def test_the_run_scored_seed_42_with_the_frozen_temperature():
    seed42 = json.loads((RESULTS / "m4_seed_calibration.json").read_text())["42"]
    assert seed42["temperature"] == frozen.temperature_t
    assert seed42["threshold"] == frozen.distilbert_threshold
