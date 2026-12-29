"""changed_untested.py lists functions changed vs main that no test file mentions."""

import importlib.util
import subprocess
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / ".claude/skills/writing-tests-from-diff/scripts/changed_untested.py"
)


def load():
    spec = importlib.util.spec_from_file_location("changed_untested", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def make_repo(tmp_path):
    (tmp_path / "src/hotel_router").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src/hotel_router/mod.py").write_text(
        "def old_tested():\n    return 1\n\n\ndef old_untested():\n    return 2\n"
    )
    (tmp_path / "tests/test_mod.py").write_text(
        "from hotel_router.mod import old_tested\n\n\ndef test_a():\n    assert old_tested() == 1\n"
    )
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "base")
    git(tmp_path, "checkout", "-q", "-b", "feat")
    return tmp_path


def test_lists_only_changed_functions_without_a_test(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "src/hotel_router/mod.py").write_text(
        "def old_tested():\n    return 10\n\n\n"
        "def old_untested():\n    return 2\n\n\n"
        "def brand_new():\n    return 3\n"
    )
    # old_tested changed but has a test; old_untested unchanged; brand_new is added.
    assert load().changed_untested(repo, "main") == [("src/hotel_router/mod.py", "brand_new")]


def test_changed_function_with_no_test_is_listed(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "src/hotel_router/mod.py").write_text(
        "def old_tested():\n    return 1\n\n\ndef old_untested():\n    return 99\n"
    )
    assert load().changed_untested(repo, "main") == [("src/hotel_router/mod.py", "old_untested")]


def test_untracked_new_script_functions_are_included(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "scripts/05_new.py").write_text("def main():\n    pass\n")
    assert load().changed_untested(repo, "main") == [("scripts/05_new.py", "main")]


def test_nothing_changed_returns_empty(tmp_path):
    repo = make_repo(tmp_path)
    assert load().changed_untested(repo, "main") == []
