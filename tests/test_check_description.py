"""The fixed rules a PR description must meet (run-item, check_description.py)."""

import subprocess
import sys
from pathlib import Path

import pytest

SYSTEM_PYTHON = "/usr/bin/python3"
SCRIPT = Path(__file__).resolve().parent.parent / (
    ".claude/skills/verify-hotel-router/scripts/check_description.py"
)
GOOD = """## Why
Because.

## What changed
A thing. Nothing else.

## Verification
### Evidence
| Before | After |
|---|---|
| 1 | 2 |

### Acceptance
| Criterion | Proof | Result |
|---|---|---|
| a | b | passed |

### Gate
uv run pytest -q: 3 passed, exit 0

## Not proven and risk
One seed.
"""


def check(tmp_path: Path, body: str) -> subprocess.CompletedProcess:
    f = tmp_path / "body.txt"
    f.write_text(body, encoding="utf-8")
    return subprocess.run([sys.executable, str(SCRIPT), str(f)], capture_output=True, text=True)


@pytest.mark.skipif(not Path(SYSTEM_PYTHON).exists(), reason="no system python3")
def test_runs_on_the_system_python3_the_skill_calls(tmp_path):
    f = tmp_path / "body.txt"
    f.write_text(GOOD, encoding="utf-8")
    r = subprocess.run([SYSTEM_PYTHON, str(SCRIPT), str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def padded(words: int) -> str:
    """GOOD with exactly `words` words."""
    extra = words - len(GOOD.split())
    return GOOD.replace("Because.", "Because." + " more" * extra)


def test_good_description_passes_and_prints_the_counts(tmp_path):
    r = check(tmp_path, GOOD)
    assert r.returncode == 0, r.stdout
    assert f"{len(GOOD.split())} words" in r.stdout


def test_550_words_pass_and_551_fail(tmp_path):
    assert check(tmp_path, padded(550)).returncode == 0
    r = check(tmp_path, padded(551))
    assert r.returncode == 1
    assert "551 words" in r.stdout


def test_39_lines_with_text_pass_and_40_fail(tmp_path):
    have = sum(1 for x in GOOD.splitlines() if x.strip())

    def with_lines(n):
        return GOOD.replace("Because.", "\n".join(["Because."] * (n - have + 1)))

    assert check(tmp_path, with_lines(39)).returncode == 0
    r = check(tmp_path, with_lines(40))
    assert r.returncode == 1
    assert "40 lines with text" in r.stdout


def test_the_attribution_line_is_not_counted(tmp_path):
    footer = "\n🤖 Generated with [Claude Code](https://claude.com/claude-code)\n"
    assert check(tmp_path, padded(550) + footer).returncode == 0


def test_missing_empty_or_reordered_headings_fail(tmp_path):
    r = check(tmp_path, GOOD.replace("## Not proven and risk\nOne seed.\n", ""))
    assert r.returncode == 1 and "## Not proven and risk" in r.stdout

    r = check(tmp_path, GOOD.replace("Because.", ""))
    assert r.returncode == 1 and "## Why is empty" in r.stdout

    moved = GOOD.replace("## Why\nBecause.\n\n", "") + "\n## Why\nBecause.\n"
    r = check(tmp_path, moved)
    assert r.returncode == 1 and "order" in r.stdout


def test_test_results_in_evidence_fail_but_are_fine_under_gate(tmp_path):
    for proof in ("519 passed", "pytest -q", "tests/test_x.py", "see test_split"):
        r = check(tmp_path, GOOD.replace("| 1 | 2 |", f"| 1 | {proof} |"))
        assert r.returncode == 1, proof
        assert "test results under ### Evidence" in r.stdout


def test_windows_line_endings_from_github_are_read(tmp_path):
    assert check(tmp_path, GOOD.replace("\n", "\r\n")).returncode == 0


def test_only_the_exact_attribution_line_is_skipped(tmp_path):
    smuggled = "\n" + "word " * 600 + "Generated with [Claude Code](x)\n"
    r = check(tmp_path, GOOD + smuggled)
    assert r.returncode == 1 and "words, limit is 550" in r.stdout


@pytest.mark.parametrize("body", ["<!--\n" + GOOD + "-->\n", "<!--\n" + GOOD])
def test_hidden_text_does_not_count(tmp_path, body):
    r = check(tmp_path, body)
    assert r.returncode == 1 and "missing heading ## Why" in r.stdout


@pytest.mark.parametrize(
    "inside",
    [
        "### Control\npytest: 522 passed",
        "```\n## x\n```\npytest -q",
        "all 522 tests pass",
        "unit tests: OK",
    ],
)
def test_test_results_cannot_hide_inside_evidence(tmp_path, inside):
    r = check(tmp_path, GOOD.replace("| 1 | 2 |", "| 1 | 2 |\n\n" + inside))
    assert r.returncode == 1 and "test results under ### Evidence" in r.stdout


def test_a_setting_with_test_in_its_name_is_not_a_test_result(tmp_path):
    r = check(tmp_path, GOOD.replace("| 1 | 2 |", "| test_size=0.1 | 2 |"))
    assert r.returncode == 0, r.stdout
