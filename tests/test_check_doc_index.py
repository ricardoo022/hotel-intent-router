"""Each spec index must list exactly the items in its folder, with a valid status."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / ".github/scripts/check_doc_index.py"
HEADER = "| Feature | Status | What it does |\n|---|---|---|\n"


def build(root: Path, designs: str = "", pages: str = "") -> None:
    for folder, rows in (("design-docs", designs), ("product-specs", pages)):
        (root / "docs" / folder).mkdir(parents=True, exist_ok=True)
        (root / "docs" / folder / "index.md").write_text(f"# Index\n\n{HEADER}{rows}")


def run(root: Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--root", str(root)]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_matching_indexes_pass(tmp_path):
    build(tmp_path, "| x | draft | a |\n", "| x | draft | a |\n")
    (tmp_path / "docs/design-docs/x.md").write_text("# x\n")
    (tmp_path / "docs/product-specs/x.html").write_text("<p>x</p>")
    result = run(tmp_path)
    assert result.returncode == 0, result.stdout
    assert "OK" in result.stdout


def test_empty_folders_pass(tmp_path):
    build(tmp_path)
    assert run(tmp_path).returncode == 0


def test_any_header_text_is_skipped(tmp_path):
    for folder in ("design-docs", "product-specs"):
        (tmp_path / "docs" / folder).mkdir(parents=True)
        (tmp_path / "docs" / folder / "index.md").write_text(
            "# Index\n\n| Item | State | Notes |\n|---|---|---|\n"
        )
    result = run(tmp_path)
    assert result.returncode == 0, result.stdout


def test_file_without_a_row_fails(tmp_path):
    build(tmp_path)
    (tmp_path / "docs/design-docs/x.md").write_text("# x\n")
    result = run(tmp_path)
    assert result.returncode == 1
    assert "no row for" in result.stdout and "x" in result.stdout


def test_row_without_a_file_fails(tmp_path):
    build(tmp_path, pages="| y | draft | a |\n")
    result = run(tmp_path)
    assert result.returncode == 1
    assert "`y`" in result.stdout and "y.html" in result.stdout


def test_bad_status_fails(tmp_path):
    build(tmp_path, "| x | done | a |\n")
    (tmp_path / "docs/design-docs/x.md").write_text("# x\n")
    result = run(tmp_path)
    assert result.returncode == 1
    assert "done" in result.stdout


def test_missing_index_fails(tmp_path):
    build(tmp_path)
    (tmp_path / "docs/product-specs/index.md").unlink()
    result = run(tmp_path)
    assert result.returncode == 1
    assert "docs/product-specs/index.md is missing" in result.stdout


def test_link_and_backticks_in_the_first_cell_count(tmp_path):
    build(tmp_path, "| [`x`](x.md) | `approved` | a |\n")
    (tmp_path / "docs/design-docs/x.md").write_text("# x\n")
    result = run(tmp_path)
    assert result.returncode == 0, result.stdout


def test_other_suffixes_are_ignored(tmp_path):
    build(tmp_path)
    (tmp_path / "docs/product-specs/notes.md").write_text("# n\n")
    (tmp_path / "docs/design-docs/page.html").write_text("<p>p</p>")
    assert run(tmp_path).returncode == 0


def test_the_repo_indexes_pass():
    result = run(ROOT)
    assert result.returncode == 0, result.stdout


@pytest.mark.skipif(not Path("/usr/bin/python3").exists(), reason="no system python3")
def test_runs_on_the_system_python(tmp_path):
    build(tmp_path)
    cmd = ["/usr/bin/python3", str(SCRIPT), "--root", str(tmp_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_a_folder_named_like_an_item_is_ignored(tmp_path):
    build(tmp_path)
    (tmp_path / "docs/design-docs/sub.md").mkdir()
    assert run(tmp_path).returncode == 0


def test_an_escaped_pipe_stays_in_the_cell(tmp_path):
    build(tmp_path, "| y\\|z | draft | a |\n")
    result = run(tmp_path)
    assert "row `y\\|z` has no" in result.stdout
    assert "has status" not in result.stdout


def test_a_table_without_a_separator_keeps_its_first_row(tmp_path):
    for folder in ("design-docs", "product-specs"):
        (tmp_path / "docs" / folder).mkdir(parents=True)
    (tmp_path / "docs/design-docs/index.md").write_text("| Feature | Status |\n| x | draft |\n")
    (tmp_path / "docs/product-specs/index.md").write_text(f"{HEADER}")
    (tmp_path / "docs/design-docs/x.md").write_text("# x\n")
    assert run(tmp_path).returncode == 0


def test_a_duplicate_row_fails(tmp_path):
    build(tmp_path, "| x | draft | a |\n| x | draft | b |\n")
    (tmp_path / "docs/design-docs/x.md").write_text("# x\n")
    result = run(tmp_path)
    assert result.returncode == 1
    assert "more than one row" in result.stdout
