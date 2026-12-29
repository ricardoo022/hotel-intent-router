"""A spec added or changed in a PR must end up with a "## PR plan" table with estimates."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / ".github/scripts/check_spec_plan.py"
HEAD_ROW = (
    "| PR | What it delivers (works end to end on its own) | Estimated code lines |\n|---|---|---|"
)
GOOD = f"# S\n\n## PR plan\n\n{HEAD_ROW}\n| 1 | the thing | ~250 |\n| 2 | the rest | 400 |\n"
SPECS = "docs/superpowers/specs"


def run(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), *args]
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def check(tmp_path: Path, text: str) -> subprocess.CompletedProcess:
    (tmp_path / "spec.md").write_text(text)
    return run(tmp_path, "spec.md")


def test_good_plan_passes(tmp_path):
    result = check(tmp_path, GOOD)
    assert result.returncode == 0, result.stdout


def test_design_template_passes_the_plan_check(tmp_path):
    template = (
        Path(__file__).resolve().parent.parent / ".claude/skills/writing-specs/templates/design.md"
    )
    result = check(tmp_path, template.read_text())
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("# S\n\n## Plan\n\ntext\n", "no `## PR plan` section"),
        ("## PR plan\n\ntext only\n\n## Later\n\n" + HEAD_ROW + "\n| 1 | a | 2 |\n", "no table"),
        (f"## PR plan\n\n{HEAD_ROW}\n", "no rows"),
        ("## PR plan\n\n| PR | What |\n|---|---|\n| 1 | a |\n", "no `Estimated code lines` column"),
        (f"## PR plan\n\n{HEAD_ROW}\n| 1 | a | 200 |\n| 2 | b | TBD |\n", "no numeric estimate"),
        (f"## PR plan\n\n{HEAD_ROW}\n| 1 | a | |\n", "no numeric estimate"),
        (f"# S\n\n```markdown\n{GOOD}```\n", "no `## PR plan` section"),
        (f"~~~\n{GOOD}~~~\n", "no `## PR plan` section"),
        (f"````\n```\n{GOOD}```\n````\n", "no `## PR plan` section"),
        (f"```\n{GOOD}", "no `## PR plan` section"),
        (f"<!--\n{GOOD}-->\n", "no `## PR plan` section"),
        (f"{GOOD}\n| 3 | late | TBD |\n", "more than one table"),
        (f"## PR plan\n\n{HEAD_ROW}\n| 1 | a | 1,2,3 |\n", "no numeric estimate"),
        (f"## PR plan\n\n{HEAD_ROW}\n| 1 | a | 0, |\n", "no numeric estimate"),
    ],
    ids=[
        "no-section",
        "no-table",
        "no-rows",
        "no-column",
        "word",
        "empty",
        "in-code-fence",
        "in-tilde-fence",
        "nested-fence",
        "unclosed-fence",
        "in-comment",
        "row-after-blank-line",
        "bad-thousands",
        "trailing-comma",
    ],
)
def test_bad_plan_fails(tmp_path, text, reason):
    result = check(tmp_path, text)
    assert result.returncode == 1
    assert "::error file=spec.md::" in result.stdout and reason in result.stdout


@pytest.mark.parametrize(
    "before",
    [
        "Hide with `<!--` in markdown.\n\n```\na --> b\n```\n",
        "````\n```\n````\n\n```\nx\n```\n",
        "```a``` is inline code, not a fence.\n",
    ],
    ids=["inline-comment-mark", "nested-fence-before", "inline-triple-backticks"],
)
def test_text_before_the_plan_does_not_hide_it(tmp_path, before):
    result = check(tmp_path, before + "\n" + GOOD)
    assert result.returncode == 0, result.stdout


def test_table_under_a_later_subheading_is_not_part_of_the_plan(tmp_path):
    result = check(tmp_path, GOOD + "\n### Notes\n\n| a |\n|---|\n| b |\n")
    assert result.returncode == 0, result.stdout


def test_only_specs_changed_by_the_pr_are_checked(tmp_path, git, commit):
    git(tmp_path, "init", "-q")
    base = commit(tmp_path, {f"{SPECS}/old.md": "# no plan\n", f"{SPECS}/gone.md": "# x\n"})
    (tmp_path / SPECS / "gone.md").unlink()
    commit(tmp_path, {f"{SPECS}/new.md": GOOD, "docs/notes.md": "# not a spec\n"})
    result = run(tmp_path, "--base", base)
    assert result.returncode == 0, result.stdout
    assert "new.md" in result.stdout and "old.md" not in result.stdout

    commit(tmp_path, {f"{SPECS}/old.md": "# still no plan\n"})
    result = run(tmp_path, "--base", base)
    assert result.returncode == 1
    assert f"::error file={SPECS}/old.md::" in result.stdout


def test_designs_changed_by_the_pr_are_checked_too(tmp_path, git, commit):
    git(tmp_path, "init", "-q")
    base = commit(tmp_path, {"docs/notes.md": "x\n"})
    commit(tmp_path, {"docs/design-docs/new.md": "# no plan\n"})
    result = run(tmp_path, "--base", base)
    assert result.returncode == 1 and "::error file=docs/design-docs/new.md::" in result.stdout


def test_the_designs_index_is_not_a_spec(tmp_path, git, commit):
    git(tmp_path, "init", "-q")
    base = commit(tmp_path, {"docs/notes.md": "x\n"})
    commit(tmp_path, {"docs/design-docs/index.md": "| Item | Status |\n"})
    assert run(tmp_path, "--base", base).returncode == 0


def test_spec_is_read_at_head_and_from_the_fork_point(tmp_path, git, commit):
    git(tmp_path, "init", "-q", "-b", "main")
    commit(tmp_path, {f"{SPECS}/old.md": "# no plan\n"})
    git(tmp_path, "checkout", "-qb", "pr")
    head = commit(tmp_path, {f"{SPECS}/new.md": GOOD})
    git(tmp_path, "checkout", "-q", "main")
    base = commit(tmp_path, {f"{SPECS}/theirs.md": "# no plan\n"})
    git(tmp_path, "checkout", "-q", "pr")
    (tmp_path / SPECS / "new.md").write_text("# edited on disk, not committed\n")
    result = run(tmp_path, "--base", base, "--head", head)
    assert result.returncode == 0, result.stdout
    assert "theirs.md" not in result.stdout


def test_renamed_spec_is_checked(tmp_path, git, commit):
    git(tmp_path, "init", "-q")
    base = commit(tmp_path, {f"{SPECS}/old.md": "# no plan\n"})
    git(tmp_path, "mv", f"{SPECS}/old.md", f"{SPECS}/renamed.md")
    commit(tmp_path, {})
    result = run(tmp_path, "--base", base)
    assert result.returncode == 1 and "renamed.md" in result.stdout


def test_no_spec_changed_passes(tmp_path, git, commit):
    git(tmp_path, "init", "-q")
    base = commit(tmp_path, {f"{SPECS}/old.md": "# no plan\n"})
    commit(tmp_path, {"src/a.py": "x\n"})
    result = run(tmp_path, "--base", base)
    assert result.returncode == 0
    assert "No spec" in result.stdout


@pytest.mark.skipif(not Path("/usr/bin/python3").exists(), reason="no system python3")
def test_runs_on_the_system_python(tmp_path):
    """Run by hand with plain `python3`, which is 3.9 on macOS."""
    (tmp_path / "spec.md").write_text(GOOD)
    cmd = ["/usr/bin/python3", str(SCRIPT), "spec.md"]
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_writing_specs_saves_specs_where_the_checker_reads():
    skill = SCRIPT.parents[2] / ".claude/skills/writing-specs/SKILL.md"
    text = skill.read_text(encoding="utf-8")
    checker = SCRIPT.read_text(encoding="utf-8")
    assert f'SPECS = "{SPECS}/"' in checker
    assert "**Save specs to:** new items use" in text
    assert "`docs/design-docs/<item>.md`" in text and f"`{SPECS}/<item>.md`" in text
    assert "docs/superpowers/plans/YYYY" not in text and "plans/<filename>" not in text


def plan_with(estimate: str) -> str:
    return f"## PR plan\n\n{HEAD_ROW}\n| 1 | the thing | {estimate} |\n"


@pytest.mark.parametrize("estimate", ["601", "3,400", "~650"])
def test_row_over_the_fail_limit_fails(tmp_path, estimate):
    result = check(tmp_path, plan_with(estimate))
    assert result.returncode == 1
    assert "::error file=spec.md::" in result.stdout
    assert "`1`" in result.stdout and "split" in result.stdout


@pytest.mark.parametrize("estimate", ["401", "600"])
def test_row_over_the_warn_limit_warns(tmp_path, estimate):
    result = check(tmp_path, plan_with(estimate))
    assert result.returncode == 0, result.stdout
    assert "::warning file=spec.md::" in result.stdout and "`1`" in result.stdout


@pytest.mark.parametrize("estimate", ["400", "~400"])
def test_row_at_the_warn_limit_is_quiet(tmp_path, estimate):
    result = check(tmp_path, plan_with(estimate))
    assert result.returncode == 0, result.stdout
    assert "::warning" not in result.stdout


def test_limits_come_from_pr_size():
    source = SCRIPT.read_text(encoding="utf-8")
    assert "from pr_size import" in source
    assert "WARN_OVER" in source and "FAIL_OVER" in source
    assert not re.search(r"\b(400|600)\b", source)
