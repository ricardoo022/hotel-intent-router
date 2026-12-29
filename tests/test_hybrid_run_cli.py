"""M7 X2 task 3: `scripts/25_hybrid_run.py` --check and --run, no paid call."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def run_script(*args, key=None):
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    env |= {} if key is None else {"OPENROUTER_API_KEY": key}
    cmd = [sys.executable, str(ROOT / "scripts/25_hybrid_run.py"), *args]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)


def test_check_prints_preflight_ok_on_the_real_service(real_service_url):
    result = run_script("--check", "--service-url", real_service_url)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "preflight OK"
    assert "hybrid_cutoff: 0.9" in lines
    assert "setups: ['model_only_none', 'model_only_m4', 'llm_only', 'hybrid']" in lines


@pytest.mark.parametrize("key", [None, "bad key\n"])
def test_run_without_a_good_key_exits_1_and_writes_nothing(tmp_path, key, closed_url):
    records = tmp_path / "records.csv"
    args = ("--run", "--service-url", closed_url, "--records", str(records))
    result = run_script(*args, key=key)
    assert result.returncode == 1
    assert "OPENROUTER_API_KEY" in result.stderr
    assert not records.exists()


def test_check_on_a_closed_port_exits_1(closed_url, onnx_file):
    result = run_script("--check", "--service-url", closed_url)
    assert result.returncode == 1
    assert "service does not match the saved model" in result.stderr
