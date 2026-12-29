"""The table that goes in a PR's Evidence section (verify-hotel-router, approval_card.py)."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

SYSTEM_PYTHON = "/usr/bin/python3"
SCRIPT = Path(__file__).resolve().parent.parent / (
    ".claude/skills/verify-hotel-router/scripts/approval_card.py"
)
GOLD = [("a", "check_in"), ("b", "check_in"), ("c", "invoices"), ("d", "invoices"), ("off", "")]


def write(path: Path, header: list[str], rows: list) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def predictions(path: Path, right: set[str], set_name: str = "synthetic_val") -> Path:
    rows = [(t, g, g if t in right else "wrong", set_name) for t, g in GOLD]
    rows.append(("other", "check_in", "check_in", "bitext_val"))
    return write(path, ["text", "gold", "predicted", "set"], rows)


def card(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    gold = write(tmp_path / "synthetic_val.csv", ["text", "intent"], GOLD)
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--gold", str(gold), *args],
        capture_output=True,
        text=True,
    )


def models(tmp_path: Path) -> str:
    before = predictions(tmp_path / "before.csv", {"a"})
    after = predictions(tmp_path / "after.csv", {"b", "c", "d"})
    return f"baseline={before},{after}"


def row(out: str) -> list[str]:
    line = next(x for x in out.splitlines() if x.startswith("| baseline "))
    return [c.strip() for c in line.strip("|").split("|")]


@pytest.mark.skipif(not Path(SYSTEM_PYTHON).exists(), reason="no system python3")
def test_runs_on_the_system_python3_the_skill_calls(tmp_path):
    gold = write(tmp_path / "synthetic_val.csv", ["text", "intent"], GOLD)
    args = [SYSTEM_PYTHON, str(SCRIPT), "--gold", str(gold), "--model", models(tmp_path)]
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_counts_in_list_rows_only_with_fixed_and_broken(tmp_path):
    r = card(tmp_path, "--model", models(tmp_path))
    assert r.returncode == 0, r.stderr
    assert row(r.stdout)[1:4] == ["1/4", "3/4", "+3 / -1"]


def test_without_a_fresh_run_it_says_the_model_was_not_rerun(tmp_path):
    r = card(tmp_path, "--model", models(tmp_path))
    assert row(r.stdout)[-1] == "recounted only, model not rerun"
    assert row(r.stdout)[-2] == "not run"


def test_rerun_is_claimed_only_when_the_fresh_file_matches_byte_for_byte(tmp_path):
    model = models(tmp_path)
    same = tmp_path / "fresh.csv"
    same.write_bytes((tmp_path / "after.csv").read_bytes())
    r = card(tmp_path, "--model", model, "--fresh", f"baseline={same}")
    assert row(r.stdout)[-1] == "fresh file given, identical"

    different = predictions(tmp_path / "different.csv", {"b"})
    r = card(tmp_path, "--model", model, "--fresh", f"baseline={different}")
    assert r.returncode == 1
    assert row(r.stdout)[-1] == "RERUN DIFFERS"


def test_control_below_the_real_result_passes(tmp_path):
    control = predictions(tmp_path / "control.csv", {"a", "b"})
    r = card(tmp_path, "--model", models(tmp_path), "--control", f"baseline={control}")
    assert r.returncode == 0, r.stderr
    assert row(r.stdout)[-2] == "0 of 1 reached 3 (best 2)"


def test_control_that_reaches_the_real_result_fails(tmp_path):
    control = predictions(tmp_path / "control.csv", {"a", "b", "c"})
    r = card(tmp_path, "--model", models(tmp_path), "--control", f"baseline={control}")
    assert r.returncode == 1
    assert row(r.stdout)[-2] == "FAIL: 1 of 1 reached 3 (best 3)"


def test_refuses_a_test_set_file(tmp_path):
    bad = predictions(tmp_path / "bad.csv", {"a"}, set_name="synthetic_test")
    r = card(tmp_path, "--model", f"baseline={bad},{bad}")
    assert r.returncode == 2
    assert "test set" in r.stderr


def test_refuses_a_file_that_misses_a_message(tmp_path):
    model = models(tmp_path)
    after = tmp_path / "after.csv"
    lines = after.read_text(encoding="utf-8").splitlines(keepends=True)
    after.write_text("".join(x for x in lines if not x.startswith("c,")), encoding="utf-8")
    r = card(tmp_path, "--model", model)
    assert r.returncode == 2
    assert "3 of 4" in r.stderr


def test_the_after_file_itself_is_not_a_fresh_run(tmp_path):
    model = models(tmp_path)
    r = card(tmp_path, "--model", model, "--fresh", f"baseline={tmp_path / 'after.csv'}")
    assert r.returncode == 2 and "same file" in r.stderr


def test_refuses_a_test_set_file_by_name_alone(tmp_path):
    bad = predictions(tmp_path / "synthetic_test.csv", {"a"})
    r = card(tmp_path, "--model", f"baseline={bad},{bad}")
    assert r.returncode == 2 and "test set" in r.stderr


def test_no_message_text_is_ever_printed(tmp_path):
    secret = "please bring towels"
    gold = write(tmp_path / "gold.csv", ["text", "intent"], [(secret, "check_in")])
    header = ["text", "predicted", "set"]
    once = [(secret, "check_in", "synthetic_val")]
    good = write(tmp_path / "p.csv", header, once)
    twice = write(tmp_path / "q.csv", header, once * 2)
    for files in (f"{good},{good}", f"{good},{twice}"):
        args = [sys.executable, str(SCRIPT), "--gold", str(gold), "--model", f"m={files}"]
        r = subprocess.run(args, capture_output=True, text=True)
        assert secret not in r.stdout + r.stderr


def test_the_gain_range_is_calculated_from_the_data(tmp_path):
    same = predictions(tmp_path / "same.csv", {"a"})
    r = card(tmp_path, "--model", f"baseline={same},{same}")
    assert row(r.stdout)[4] == "0.0 to 0.0"
    none = predictions(tmp_path / "none.csv", set())
    every = predictions(tmp_path / "every.csv", {"a", "b", "c", "d"})
    r = card(tmp_path, "--model", f"baseline={none},{every}")
    assert row(r.stdout)[4] == "100.0 to 100.0"


def test_status_line_reports_the_real_check_results(tmp_path):
    fake = tmp_path / "bin" / "gh"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = api ]; then echo 4; exit 0; fi\n'
        'echo \'{"headRefOid":"abcdef123456","baseRefName":"main",\'\n'
        'echo \'"statusCheckRollup":[{"name":"check","conclusion":"FAILURE"}]}\'\n'
    )
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}"}
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--pr", "9"], capture_output=True, text=True, env=env
    )
    assert r.returncode == 0, r.stderr
    assert "`abcdef1`: checks: check failure; 4 commits behind `main`" in r.stdout
