"""bite_check.py breaks one line, runs one test, and always restores the file."""

import subprocess
import sys
import time
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / ".claude/skills/writing-tests-from-diff/scripts/bite_check.py"
)

SRC = "def add(a, b):\n    return a + b\n"
TEST = (
    "from calc import add\n\n\n"
    "def test_add():\n    assert add(1, 2) == 3\n\n\n"
    "def test_add_zero_loose():\n    assert add(0, 0) == 0\n"
)


def setup(tmp_path):
    (tmp_path / "calc.py").write_text(SRC)
    (tmp_path / "test_calc.py").write_text(TEST)
    return tmp_path


def run(repo, line, replacement, node):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "calc.py", str(line), replacement, node],
        cwd=repo,
        capture_output=True,
        text=True,
    )


def test_bit_when_test_fails_on_broken_code_and_file_is_restored(tmp_path):
    repo = setup(tmp_path)
    r = run(repo, 2, "return a - b", "test_calc.py::test_add")
    assert r.returncode == 0
    assert "BIT" in r.stdout and "DID NOT BITE" not in r.stdout
    assert (repo / "calc.py").read_text() == SRC


def test_did_not_bite_when_test_still_passes(tmp_path):
    repo = setup(tmp_path)
    r = run(repo, 2, "return a - b", "test_calc.py::test_add_zero_loose")
    assert r.returncode == 1
    assert "DID NOT BITE" in r.stdout
    assert (repo / "calc.py").read_text() == SRC


def test_error_exit_and_file_untouched_when_test_already_fails(tmp_path):
    repo = setup(tmp_path)
    (repo / "test_calc.py").write_text(TEST.replace("== 3", "== 4"))
    r = run(repo, 2, "return a - b", "test_calc.py::test_add")
    assert r.returncode == 2
    assert (repo / "calc.py").read_text() == SRC


def test_error_exit_on_line_out_of_range(tmp_path):
    repo = setup(tmp_path)
    r = run(repo, 50, "pass", "test_calc.py::test_add")
    assert r.returncode == 2
    assert (repo / "calc.py").read_text() == SRC


def test_restores_file_when_interrupted(tmp_path):
    repo = setup(tmp_path)
    # A test that hangs on the broken code; we kill the script mid-run with SIGINT.
    (repo / "test_calc.py").write_text(
        "import time\nfrom calc import add\n\n\n"
        "def test_slow():\n    if add(1, 2) != 3:\n        time.sleep(30)\n"
    )
    p = subprocess.Popen(
        [sys.executable, str(SCRIPT), "calc.py", "2", "return a - b", "test_calc.py::test_slow"],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    for _ in range(100):
        if (repo / "calc.py").read_text() != SRC:
            break
        time.sleep(0.1)
    assert (repo / "calc.py").read_text() != SRC  # the break was applied
    p.send_signal(2)
    p.wait(timeout=20)
    assert (repo / "calc.py").read_text() == SRC
