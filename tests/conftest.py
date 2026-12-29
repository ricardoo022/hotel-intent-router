"""Shared test fixtures: a throwaway git repository, and the real Docker model service."""

import hashlib
import json
import shutil
import socket
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
ONNX = MODELS / "onnx" / "distilbert_varied_seed42.onnx"
EXPORT_CHECK = ROOT / "results" / "m5_export_check.json"


@pytest.fixture
def onnx_file() -> Path:
    """The real ONNX file; skips the test when models/ is absent (it is not in git, as in CI)."""
    if not ONNX.is_file():
        pytest.skip("models/onnx not present")
    return ONNX


@pytest.fixture
def closed_url() -> str:
    """A local URL where nothing listens."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{listener.getsockname()[1]}"


@pytest.fixture(scope="session")
def real_service_url():
    """The real model service in Docker on 127.0.0.1, using the repo code and models/."""
    if shutil.which("docker") is None or not ONNX.is_file():
        pytest.skip("needs Docker and models/ (not in git)")
    expected = json.loads(EXPORT_CHECK.read_text(encoding="utf-8"))["onnx_sha256"]
    with ONNX.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(
            f"{ONNX} sha256 {actual} is not the committed export {expected}; wrong model"
        )
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("Docker daemon is not available")
    tag = f"hotel-router-test:{uuid.uuid4().hex[:8]}"
    name = f"hotel-router-real-{uuid.uuid4().hex[:8]}"
    built = started = False
    try:
        subprocess.run(
            ["docker", "build", "-q", "-t", tag, str(ROOT)], check=True, capture_output=True
        )
        built = True
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", name,
                "-p", f"127.0.0.1:{port}:8000",
                "-v", f"{MODELS}:/app/models:ro", tag,
            ],
            check=True,
            capture_output=True,
        )  # fmt: skip
        started = True
        url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.25)
        else:
            logs = subprocess.run(
                ["docker", "logs", name], capture_output=True, text=True, check=False
            )
            raise RuntimeError(f"real service did not become healthy: {logs.stderr[-500:]}")
        yield url
    finally:
        if started:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if built:
            subprocess.run(["docker", "rmi", tag], capture_output=True)


@pytest.fixture
def git():
    def run(repo: Path, *args: str) -> str:
        cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
        done = subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    return run


@pytest.fixture
def commit(git):
    """Write the files, commit everything and return the commit's sha."""

    def run(repo: Path, files: dict[str, str]) -> str:
        for name, text in files.items():
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "c", "--allow-empty")
        return git(repo, "rev-parse", "HEAD")

    return run
