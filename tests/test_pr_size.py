"""The PR size check: what counts as a code line, and the warn / fail / label-escape verdicts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / ".github/scripts/pr_size.py"
REASON = "Big change reason: one generated table"


@pytest.fixture
def repo(tmp_path: Path, git, commit) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    commit(tmp_path, {"README.md": "x\n"})
    return tmp_path


def size(repo: Path, base: str, labels=(), body="", head="HEAD") -> subprocess.CompletedProcess:
    event = repo / ".git" / "event.json"
    pr = {"labels": [{"name": n} for n in labels], "body": body}
    event.write_text(json.dumps({"pull_request": pr}))
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"}
    cmd = [sys.executable, str(SCRIPT), "--base", base, "--head", head, "--event", str(event)]
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, env=env)


def lines(n: int) -> str:
    return "".join(f"x{i}\n" for i in range(n))


def test_counts_only_code_folders(repo, commit):
    base = commit(repo, {"src/a.py": lines(5)})
    commit(
        repo,
        {
            "src/a.py": lines(3),  # 2 deleted
            "scripts/b.py": lines(4),
            "tests/c.py": lines(1),
            "docs/d.md": lines(900),
            "results/e.csv": lines(900),
            ".claude/f.py": lines(900),
            ".github/g.py": lines(900),
            "uv.lock": lines(900),
        },
    )
    run = size(repo, base)
    assert run.returncode == 0
    assert "Code lines: 7 " in run.stdout
    assert "src/a.py" in run.stdout and "docs/d.md" not in run.stdout


def test_pure_rename_counts_zero(repo, git, commit):
    base = commit(repo, {"src/a.py": lines(700)})
    git(repo, "mv", "src/a.py", "src/b.py")
    commit(repo, {})
    assert "Code lines: 0 " in size(repo, base).stdout


@pytest.mark.parametrize(
    ("count", "code", "annotation"),
    [(400, 0, None), (401, 0, "::warning"), (600, 0, "::warning"), (601, 1, "::error")],
)
def test_limits(repo, count, code, annotation, commit):
    base = commit(repo, {})
    commit(repo, {"src/a.py": lines(count)})
    run = size(repo, base)
    assert run.returncode == code
    if annotation:
        assert annotation in run.stdout
    else:
        assert "::" not in run.stdout


def test_label_and_reason_escape(repo, commit):
    base = commit(repo, {})
    commit(repo, {"src/a.py": lines(601)})
    run = size(repo, base, labels=["big-change"], body=f"## Why\r\n\r\n{REASON}\r\n")
    assert run.returncode == 0
    assert "::warning" in run.stdout and "one generated table" in run.stdout


@pytest.mark.parametrize(
    ("labels", "body"),
    [
        (["big-change"], ""),
        ([], REASON),
        (["big-change"], "Big change reason:\nnext line"),
        (["big-change"], f"<!--\n{REASON}\n-->"),
        (["big-change"], "Big change reason: <why>"),
    ],
    ids=["label-only", "reason-only", "empty-reason", "reason-in-comment", "placeholder"],
)
def test_escape_needs_both(repo, labels, body, commit):
    base = commit(repo, {})
    commit(repo, {"src/a.py": lines(601)})
    assert size(repo, base, labels=labels, body=body).returncode == 1


def test_commits_on_base_do_not_count(repo, git, commit):
    git(repo, "checkout", "-qb", "pr")
    head = commit(repo, {"src/mine.py": lines(3)})
    git(repo, "checkout", "-q", "main")
    base = commit(repo, {"src/theirs.py": lines(700)})
    assert "Code lines: 3 " in size(repo, base, head=head).stdout


def test_base_alone_and_step_summary(repo, commit):
    """How you run it by hand (no --head, no --event), plus the job summary CI shows."""
    base = commit(repo, {})
    commit(repo, {"src/a.py": lines(2)})
    summary = repo / ".git" / "summary.md"
    env = {**os.environ, "GITHUB_STEP_SUMMARY": str(summary)}
    cmd = [sys.executable, str(SCRIPT), "--base", base]
    subprocess.run(cmd, cwd=repo, check=True, capture_output=True, env=env)
    assert "src/a.py" in summary.read_text()


def test_gitattributes_cannot_hide_python(repo, commit):
    base = commit(repo, {})
    commit(repo, {".gitattributes": "*.py -diff\n", "src/a.py": lines(7)})
    assert "Code lines: 7 " in size(repo, base).stdout


def test_binary_file_counts_zero(repo, commit):
    base = commit(repo, {})
    commit(repo, {"tests/fixtures/blob.bin": "a\0b\n" * 9})
    run = size(repo, base)
    assert run.returncode == 0 and "Code lines: 0 " in run.stdout


def test_code_moved_out_still_counts_its_edits(repo, git, commit):
    base = commit(repo, {"src/a.py": lines(100)})
    (repo / "docs").mkdir()
    git(repo, "mv", "src/a.py", "docs/a.py")
    commit(repo, {"docs/a.py": lines(90)})
    assert "Code lines: 10 " in size(repo, base).stdout
