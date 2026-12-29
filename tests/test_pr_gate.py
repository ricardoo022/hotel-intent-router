"""The repo's PR gate (.agents/hooks/pr_gate.py) blocks a PR that skips the proof steps.

Each test runs the real hook the way Claude Code does: hook JSON on stdin, exit 2 + stderr
to block. The repo under test is a throwaway git repo with `main` and a PR branch.
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOK = REPO_ROOT / ".agents" / "hooks" / "pr_gate.py"
CHECK = REPO_ROOT / ".claude/skills/verify-hotel-router/scripts/check_description.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
PR15_FILES = (FIXTURES / "pr15_changed_files.txt").read_text().split()
PR16_ORIGINAL_BODY = (FIXTURES / "pr16_original_body.txt").read_text()
# .claude/settings.json runs `python3` from Claude Code's PATH, not the project venv
# (on macOS that is /usr/bin/python3, 3.9), so the hook must run on the system one.
SYSTEM_PYTHON = shutil.which("python3", path=os.defpath)


def git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_repo(tmp_path, changed_files):
    """A repo whose PR branch changes `changed_files` against `main`. Returns (repo, head sha)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "README.md").write_text("base\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    git(repo, "checkout", "-qb", "pr")
    commit_files(repo, changed_files, "change")
    return repo, git(repo, "rev-parse", "HEAD")


def commit_files(repo, paths, message):
    for p in paths:
        f = repo / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"{message}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", message)


def add_judge_review(repo, reviewed_sha, name="docs/reviews/item.md"):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# Reviews\n\n## Agent as a judge (ml-judge)\n\nJudge reviewed commit: {reviewed_sha}\n"
        "Verdict: Accept with caveats\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "review")


def make_capture(tmp_path):
    """Files written by verify-hotel-router's capture.sh for one step."""
    evid = tmp_path / "hotel-router-verify" / "20261125-120000-1" / "evidence"
    evid.mkdir(parents=True)
    for ext, text in [("cmd", "uv run python scripts/04_train_baseline.py\n"), ("exit", "0\n")]:
        (evid / f"train-baseline.{ext}").write_text(text)
    (evid / "train-baseline.out").write_text("synthetic_val: accuracy 0.4, macro-F1 0.4023\n")
    return evid / "train-baseline.out"


def good_body(capture):
    return (
        "## Why\n\nThe baseline was never run.\n\n## What changed\n\nIt runs. Data unchanged.\n\n"
        "## Verification\n\n### Evidence\n\n"
        f"Proof: `{capture}`\n```\nsynthetic_val: accuracy 0.4, macro-F1 0.4023\n```\n\n"
        "### Acceptance\n\n| Criterion | Proof | Result |\n| --- | --- | --- |\n"
        "| baseline runs | scripts/04 | passed |\n\n### Gate\n\n- pytest -> exit 0\n\n"
        "## Not proven and risk\n\nOne seed.\n"
    )


ITEM_STUB = (
    "def active_item(repo, branch):\n    return 'stub'\n\n\n"
    "def missing(repo, item, upto, head=None, branch=None):\n    return []\n"
)
_STUB_DIR = []


def stub_hooks():
    """pr_gate.py next to a stub item_gate.py: the legacy tests exercise the code-path gate only."""
    if not _STUB_DIR:
        d = Path(tempfile.mkdtemp(prefix="pr_gate_stub_"))
        (d / ".agents" / "hooks").mkdir(parents=True)
        shutil.copy(HOOK, d / ".agents" / "hooks" / "pr_gate.py")
        (d / ".agents" / "hooks" / "item_gate.py").write_text(ITEM_STUB)
        scripts = d / CHECK.parent.relative_to(REPO_ROOT)
        scripts.mkdir(parents=True)
        shutil.copy(CHECK, scripts / CHECK.name)
        _STUB_DIR.append(d / ".agents" / "hooks")
    return _STUB_DIR[0]


def run_hook(repo, command, body_file=None, real_item=False, hooks=None, mode="default", env=None):
    if body_file is not None:
        command = f"{command} --body-file {body_file}"
    payload = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(repo)}
    payload["permission_mode"] = mode
    hook = HOOK if real_item else (hooks or stub_hooks()) / "pr_gate.py"
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(REPO_ROOT), **(env or {})}
    env = {k: v for k, v in env.items() if v is not None}
    return subprocess.run(
        [SYSTEM_PYTHON, str(hook)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
    )


def assert_blocked(r):
    assert r.returncode == 2
    assert "PR blocked by the repo gate" in r.stderr


def write_body(tmp_path, body):
    f = tmp_path / "body.txt"
    f.write_text(body)
    return f


def test_pr16_original_body_on_pr15_diff_is_blocked(tmp_path):
    # PR #16's first body pasted "13 passed" as Evidence; PR #15 changed scripts/ and src/.
    repo, _ = make_repo(tmp_path, PR15_FILES)
    r = run_hook(repo, "gh pr create --draft", write_body(tmp_path, PR16_ORIGINAL_BODY))
    assert_blocked(r)
    assert "capture.sh" in r.stderr
    assert "Judge reviewed commit" in r.stderr


def test_compliant_body_with_judge_review_passes(tmp_path):
    repo, head = make_repo(tmp_path, PR15_FILES)
    add_judge_review(repo, head)
    body = write_body(tmp_path, good_body(make_capture(tmp_path)))
    r = run_hook(repo, "gh pr create --draft", body)
    assert r.returncode == 0, r.stderr


def test_cited_capture_that_does_not_exist_is_blocked(tmp_path):
    repo, head = make_repo(tmp_path, PR15_FILES)
    add_judge_review(repo, head)
    capture = make_capture(tmp_path)
    capture.unlink()
    r = run_hook(repo, "gh pr create", write_body(tmp_path, good_body(capture)))
    assert_blocked(r)
    assert "capture.sh" in r.stderr
    assert "Judge reviewed commit" not in r.stderr


def test_capture_cited_outside_evidence_section_does_not_count(tmp_path):
    repo, head = make_repo(tmp_path, PR15_FILES)
    add_judge_review(repo, head)
    capture = make_capture(tmp_path)
    body = f"## Why\n\nSee `{capture}`\n\n" + good_body("nothing here")
    r = run_hook(repo, "gh pr create", write_body(tmp_path, body))
    assert_blocked(r)


def test_missing_judge_review_is_blocked(tmp_path):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    body = write_body(tmp_path, good_body(make_capture(tmp_path)))
    r = run_hook(repo, "gh pr create", body)
    assert_blocked(r)
    assert "Judge reviewed commit" in r.stderr
    assert "capture.sh" not in r.stderr


def test_judge_review_of_an_older_commit_is_blocked_after_code_changes(tmp_path):
    repo, reviewed = make_repo(tmp_path, PR15_FILES)
    add_judge_review(repo, reviewed)
    commit_files(repo, ["src/hotel_router/baseline.py"], "edit after review")
    body = write_body(tmp_path, good_body(make_capture(tmp_path)))
    r = run_hook(repo, "gh pr create", body)
    assert_blocked(r)
    assert "Judge reviewed commit" in r.stderr


def test_judge_review_already_on_main_does_not_count(tmp_path):
    repo, head = make_repo(tmp_path, PR15_FILES)
    git(repo, "checkout", "-q", "main")
    add_judge_review(repo, head, name="docs/reviews/old.md")
    git(repo, "checkout", "-q", "pr")
    git(repo, "merge", "-q", "main", "-m", "merge main")
    body = write_body(tmp_path, good_body(make_capture(tmp_path)))
    r = run_hook(repo, "gh pr create", body)
    assert_blocked(r)


def test_docs_only_pr_needs_no_capture_or_judge(tmp_path):
    repo, _ = make_repo(tmp_path, ["README.md", "docs/plan.md"])
    r = run_hook(repo, "gh pr create", write_body(tmp_path, good_body("none needed")))
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize(
    "command",
    [
        'gh pr edit 16 --body "## Verification"',
        "cd x && gh pr create --title t --body-file b.txt",
    ],
)
def test_edit_with_body_and_chained_create_are_checked(tmp_path, command):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    assert_blocked(run_hook(repo, command))


@pytest.mark.parametrize(
    "command",
    ["gh pr edit 16 --title new", "gh pr view 16", "echo 'gh pr create'", "git status"],
)
def test_other_commands_pass(tmp_path, command):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    assert run_hook(repo, command).returncode == 0


def test_settings_register_the_gate_on_bash():
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    hooks = settings["hooks"]["PreToolUse"]
    commands = [h["command"] for m in hooks if m["matcher"] == "Bash" for h in m["hooks"]]
    assert any("pr_gate.py" in c for c in commands)


def test_capture_from_a_failed_or_empty_run_is_blocked(tmp_path):
    repo, head = make_repo(tmp_path, PR15_FILES)
    add_judge_review(repo, head)
    capture = make_capture(tmp_path)
    capture.with_suffix(".exit").write_text("1\n")
    assert_blocked(run_hook(repo, "gh pr create", write_body(tmp_path, good_body(capture))))
    capture.with_suffix(".exit").write_text("0\n")
    capture.write_text("")
    assert_blocked(run_hook(repo, "gh pr create", write_body(tmp_path, good_body(capture))))


def test_capture_older_than_the_last_code_commit_is_blocked(tmp_path):
    repo, head = make_repo(tmp_path, PR15_FILES)
    add_judge_review(repo, head)
    capture = make_capture(tmp_path)
    committed = int(git(repo, "log", "-1", "--format=%ct", head))
    for f in capture.parent.iterdir():
        os.utime(f, (committed - 100, committed - 100))
    r = run_hook(repo, "gh pr create", write_body(tmp_path, good_body(capture)))
    assert_blocked(r)
    assert "older than" in r.stderr


def test_capture_cited_in_a_table_cell_counts(tmp_path):
    repo, head = make_repo(tmp_path, PR15_FILES)
    add_judge_review(repo, head)
    capture = make_capture(tmp_path)
    body = good_body("x").replace("Proof: `x`", f"| run |{capture}|")
    r = run_hook(repo, "gh pr create", write_body(tmp_path, body))
    assert r.returncode == 0, r.stderr


def test_review_without_a_verdict_is_blocked(tmp_path):
    repo, head = make_repo(tmp_path, PR15_FILES)
    (repo / "docs" / "reviews").mkdir(parents=True, exist_ok=True)
    (repo / "docs" / "reviews" / "item.md").write_text(f"Judge reviewed commit: {head}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "fake review")
    body = write_body(tmp_path, good_body(make_capture(tmp_path)))
    assert_blocked(run_hook(repo, "gh pr create", body))


@pytest.mark.parametrize("prefix", ["env GH_PAGER= ", "command ", "GH_PAGER=cat "])
def test_prefixed_gh_is_checked(tmp_path, prefix):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    assert_blocked(run_hook(repo, f"{prefix}gh pr create --body x"))


def test_stale_origin_main_does_not_block_a_docs_only_pr(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    base = git(repo, "rev-parse", "main")
    git(repo, "update-ref", "refs/remotes/origin/main", base)
    git(repo, "checkout", "-q", "main")
    commit_files(repo, ["src/hotel_router/new.py"], "code merged on main")
    git(repo, "checkout", "-qb", "docs", "main")
    commit_files(repo, ["docs/x.md"], "docs")
    r = run_hook(repo, "gh pr create", write_body(tmp_path, good_body("none needed")))
    assert r.returncode == 0, r.stderr


def test_head_flag_judges_that_branch_not_the_checkout(tmp_path):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    git(repo, "checkout", "-q", "main")
    assert_blocked(run_hook(repo, "gh pr create --head pr --body x"))


def test_missing_main_ref_fails_closed(tmp_path):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    git(repo, "branch", "-m", "main", "trunk")
    r = run_hook(repo, "gh pr create --body x")
    assert_blocked(r)
    assert "main" in r.stderr


def test_branch_with_an_unfinished_item_is_blocked_even_on_a_docs_only_pr(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    item_gate = REPO_ROOT / ".agents" / "hooks" / "item_gate.py"
    subprocess.run([SYSTEM_PYTHON, str(item_gate), "start", "m3-b2"], cwd=repo, check=True)
    r = run_hook(repo, "gh pr create", write_body(tmp_path, PR16_ORIGINAL_BODY), real_item=True)
    assert_blocked(r)
    assert "spec: not started" in r.stderr
    assert "commit: not started" in r.stderr


ITEM_HEADER = "the item workflow (run-item skill) is incomplete."
CODE_HEADER = "so it needs proof from a real run"


def start_item(repo, branch="pr"):
    item_gate = REPO_ROOT / ".agents" / "hooks" / "item_gate.py"
    subprocess.run([SYSTEM_PYTHON, str(item_gate), "start", "m3-b2"], cwd=repo, check=True)


@pytest.mark.parametrize(
    "path",
    [
        "scripts/x.py",
        "src/hotel_router/x.py",
        "docs/superpowers/specs/x.md",
        "docs/design-docs/x.md",
        "docs/product-specs/x.html",
        "docs/reviews/x.md",
    ],
)
def test_changes_without_a_tracked_item_fail_closed(tmp_path, path):
    repo, _ = make_repo(tmp_path, [path])
    r = run_hook(repo, "gh pr create --body x", real_item=True)
    assert_blocked(r)
    assert "item_gate.py start <item>" in r.stderr and "run-item" in r.stderr


def test_docs_only_pr_without_an_item_still_passes_with_the_real_gate(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    r = run_hook(repo, "gh pr create", write_body(tmp_path, good_body("none")), real_item=True)
    assert r.returncode == 0, r.stderr


def test_item_only_problems_get_the_item_header(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    start_item(repo)
    r = run_hook(repo, "gh pr create --body x", real_item=True)
    assert_blocked(r)
    assert ITEM_HEADER in r.stderr and CODE_HEADER not in r.stderr


def test_fail_closed_only_problem_gets_the_item_header(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/superpowers/specs/x.md"])
    r = run_hook(repo, "gh pr create --body x", real_item=True)
    assert ITEM_HEADER in r.stderr and CODE_HEADER not in r.stderr


def test_code_only_problems_keep_the_old_header(tmp_path):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    r = run_hook(repo, "gh pr create --body x")
    assert_blocked(r)
    assert CODE_HEADER in r.stderr and ITEM_HEADER not in r.stderr


def test_both_groups_are_printed_when_both_fail(tmp_path):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    start_item(repo)
    r = run_hook(repo, "gh pr create --body x", real_item=True)
    assert CODE_HEADER in r.stderr and ITEM_HEADER in r.stderr


def test_item_is_evaluated_against_the_pr_head_not_the_checkout(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    state = repo / ".claude" / "state" / "items"
    state.mkdir(parents=True)
    (state / "m3-b2.json").write_text(
        json.dumps({"item": "m3-b2", "branch": "pr", "started": {"build": 1}, "gate": {}})
    )
    git(repo, "checkout", "-q", "main")
    r = run_hook(repo, "gh pr create --head pr --body x", real_item=True)
    assert_blocked(r)
    assert "item was started on" not in r.stderr
    assert "spec: not started" in r.stderr


def test_a_broken_item_gate_makes_pr_gate_skip_instead_of_crash(tmp_path):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    hooks = tmp_path / "hooks_copy"
    hooks.mkdir()
    shutil.copy(HOOK, hooks / "pr_gate.py")
    (hooks / "item_gate.py").write_text("def broken(:\n")
    body = write_body(tmp_path, good_body("none"))
    r = run_hook(repo, "gh pr create", body, hooks=hooks, real_item=False)
    assert r.returncode == 0
    assert "skipped" in r.stderr


DESCRIPTION_HEADER = "the PR description breaks a fixed rule"


def docs_pr(tmp_path, body, command="gh pr create", mode="default"):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    return run_hook(repo, command, write_body(tmp_path, body), mode=mode)


def too_long(extra=""):
    return good_body("none").replace("It runs.", "It runs." + " more" * 600) + extra


@pytest.mark.parametrize("command", ["gh pr create", "gh pr edit 16"])
def test_description_over_the_limit_is_blocked(tmp_path, command):
    r = docs_pr(tmp_path, too_long(), command)
    assert_blocked(r)
    assert DESCRIPTION_HEADER in r.stderr and "words, limit is 550" in r.stderr


def test_missing_heading_and_test_results_as_evidence_are_blocked(tmp_path):
    body = good_body("none").replace("## Not proven and risk", "## Other")
    body = body.replace("Proof: `none`", "Proof: 519 passed")
    r = docs_pr(tmp_path, body)
    assert_blocked(r)
    assert "missing heading ## Not proven and risk" in r.stderr
    assert "test results under ### Evidence" in r.stderr


def test_a_capture_path_is_not_mistaken_for_a_test_result(tmp_path):
    path = "/tmp/pytest-of-x/test_run0/hotel-router-verify/1/evidence/test_step.out"
    r = docs_pr(tmp_path, good_body(path))
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("flag", ["--body-file={}", "--body-file {}", "-F {}"])
def test_every_body_file_spelling_is_read(tmp_path, flag):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    body = write_body(tmp_path, good_body("none"))
    r = run_hook(repo, "gh pr create " + flag.format(body))
    assert r.returncode == 0, r.stderr


def test_inline_body_is_checked(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    r = run_hook(repo, 'gh pr create --body "too thin"')
    assert_blocked(r)
    assert "missing heading ## Why" in r.stderr


@pytest.mark.parametrize(
    "command",
    [
        "gh pr create --fill",
        "gh pr create --body-file missing.txt",
        "gh pr create --body-file -",
        'gh pr create --body "$(cat body.txt)"',
    ],
)
def test_a_body_the_gate_cannot_read_is_blocked(tmp_path, command):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    r = run_hook(repo, command)
    assert_blocked(r)
    assert "--body-file" in r.stderr


def test_length_exception_asks_the_user(tmp_path):
    r = docs_pr(tmp_path, too_long("\nLength-exception: two models in one table\n"))
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)["hookSpecificOutput"]
    assert out["permissionDecision"] == "ask"
    assert "two models in one table" in out["permissionDecisionReason"]
    assert "words, limit is 550" in out["permissionDecisionReason"]


@pytest.mark.parametrize("mode", ["bypassPermissions", "dontAsk"])
def test_length_exception_is_denied_when_the_user_cannot_be_asked(tmp_path, mode):
    r = docs_pr(tmp_path, too_long("\nLength-exception: reason\n"), mode=mode)
    assert_blocked(r)
    assert "can't ask" in r.stderr and not r.stdout


def test_length_exception_waives_nothing_but_length(tmp_path):
    body = too_long("\nLength-exception: reason\n").replace("## Not proven and risk", "## Other")
    r = docs_pr(tmp_path, body)
    assert_blocked(r)
    assert not r.stdout


def test_length_exception_does_not_skip_the_other_gates(tmp_path):
    repo, _ = make_repo(tmp_path, PR15_FILES)
    body = write_body(tmp_path, too_long("\nLength-exception: reason\n"))
    r = run_hook(repo, "gh pr create", body)
    assert_blocked(r)
    assert not r.stdout


def test_an_exception_line_without_need_does_not_prompt(tmp_path):
    r = docs_pr(tmp_path, good_body("none") + "\nLength-exception: reason\n")
    assert r.returncode == 0 and not r.stdout


def gate(tmp_path, command, files=None):
    """Run the gate on a docs-only PR with `good.txt` and `bad.txt` in the repo."""
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    (repo / "good.txt").write_text(good_body("none"))
    (repo / "bad.txt").write_text("too thin")
    for name, text in (files or {}).items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    return run_hook(repo, command)


@pytest.mark.parametrize(
    "command",
    [
        "gh pr edit 1 -bbad",
        "gh pr edit 1 -b=bad",
        "gh pr edit 1 -Fbad.txt",
        "gh pr edit 1 -F=bad.txt",
        "gh pr create -dF bad.txt",
        "gh pr new --body bad",
        "gh -R o/r pr create --body bad",
        'bash -c "gh pr create --body bad"',
        "gh pr edit 1 --body bad && gh pr edit 2 --body-file good.txt",
        "gh pr create --body-file good.txt -b bad",
        "cd sub && gh pr create --body-file good.txt",
        "cp bad.txt good.txt && gh pr create --body-file good.txt",
        "cat > good.txt <<EOF\nbad\nEOF\ngh pr create --body-file good.txt",
        "git status\ngh pr edit 1 --body bad",
    ],
)
def test_ways_around_the_description_check_are_blocked(tmp_path, command):
    assert_blocked(gate(tmp_path, command, {"sub/good.txt": "bad"}))


@pytest.mark.parametrize(
    "command",
    [
        "gh pr create -Fgood.txt",
        "gh pr create --body-file good.txt;echo done",
        "gh pr create --body-file good.txt 2>&1 | grep -F http",
        "gh pr create --body-file good.txt && git log -b -1",
        'gh pr create --body-file "$PWD/good.txt"',
        "env GH_PAGER= gh pr create --body-file good.txt",
        "gh pr create --help",
        'git commit -m "docs\ngh pr create --body bad"',
        "cat > note.txt <<'EOF'\ngh pr create --body bad\nEOF",
    ],
)
def test_legitimate_commands_are_not_blocked(tmp_path, command):
    r = gate(tmp_path, command)
    assert r.returncode == 0, r.stderr


def test_description_problems_still_block_when_another_check_crashes(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    hooks = stub_hooks().parent / "hooks_broken"
    hooks.mkdir(exist_ok=True)
    shutil.copy(HOOK, hooks / "pr_gate.py")
    (hooks / "item_gate.py").write_text("def broken(:\n")
    r = run_hook(repo, "gh pr create --body bad", hooks=hooks)
    assert_blocked(r)
    assert "missing heading ## Why" in r.stderr


def test_length_exception_is_denied_where_the_agent_cannot_ask(tmp_path):
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    body = write_body(tmp_path, too_long("\nLength-exception: two models in one table\n"))
    r = run_hook(repo, "gh pr create", body, env={"CLAUDE_PROJECT_DIR": None})
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_an_exception_shown_in_a_code_block_does_not_prompt(tmp_path):
    r = docs_pr(tmp_path, too_long("\n```\nLength-exception: example\n```\n"))
    assert_blocked(r)
    assert not r.stdout


@pytest.mark.parametrize(
    "command",
    [
        # A: the edit must still be seen
        "gh pr edit $(gh pr view --json number -q .number) --body bad",
        "gh pr edit 1 --title $(date) --body bad",
        'URL="$(gh pr create --body bad)"',
        'echo "url: $(gh pr edit 1 --body bad)"',
        'echo "a <<X"\ngh pr edit 1 --body bad\nX',
        "`gh pr edit 1 --body bad`",
        "cat <<EOF\n$(gh pr edit 1 --body bad)\nEOF",
        "timeout 60 gh pr edit 1 --body bad",
        # B: a substitution runs before gh reads the file
        'gh pr create --body-file good.txt --title "$(cp bad.txt good.txt)"',
        "gh pr create --body-file good.txt --title $(cp bad.txt good.txt)",
        "gh pr create --body-file good.txt --title `cp bad.txt good.txt`",
    ],
)
def test_substitutions_cannot_get_around_the_check(tmp_path, command):
    assert_blocked(gate(tmp_path, command))


def test_a_heredoc_marker_inside_quotes_hides_none_of_the_body(tmp_path):
    # C: the gate must check the same text gh sends
    body = good_body("none").replace("It runs.", "It runs.\n<<X\n" + "more " * 600 + "\nX\n")
    repo, _ = make_repo(tmp_path, ["docs/plan.md"])
    r = run_hook(repo, "gh pr create --body '" + body + "'")
    assert_blocked(r)
    assert "words, limit is 550" in r.stderr


@pytest.mark.parametrize(
    "command",
    [
        "# open the draft\ngh pr create --body-file good.txt",
        "gh pr create --body-file good.txt # it's the draft",
        "gh pr create --body-file good.txt --title 'use $(date) literally'",
        "gh pr create --body-file good.txt --title 'fix #12'",
        'echo "$(gh pr view 1)"',
    ],
)
def test_comments_and_quoted_text_are_not_blocked(tmp_path, command):
    r = gate(tmp_path, command)
    assert r.returncode == 0, r.stderr
