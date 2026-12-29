"""The per-item phase gate (.agents/hooks/item_gate.py) stops a workflow from skipping a phase.

Each test runs the real script on the system python3 (like test_pr_gate.py) in a throwaway git
repo with `main` and a feature branch. Skill/Agent calls are simulated by writing lines to
.claude/state/calls.jsonl, exactly what the `log` subcommand writes.
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOK = REPO_ROOT / ".agents" / "hooks" / "item_gate.py"
SYSTEM_PYTHON = shutil.which("python3", path=os.defpath)
ITEM = "m3-b2"
SPEC_CALLS = [
    "writing-specs",
    "pstack:architect",
    "ml-decision-review",
    "pstack:principle-sequence-verifiable-units",
    "ml-science-discipline",
]
VERIFY_CALLS = ["verify-hotel-router", "pstack:principle-prove-it-works", "ml-decision-review"]
SPEC_FILE = f"docs/design-docs/{ITEM}.md"
OLD_SPEC_FILE = f"docs/superpowers/specs/{ITEM}.md"
PAGE_FILE = f"docs/product-specs/{ITEM}.html"
GOOD_PAGE = (REPO_ROOT / "docs" / "product-specs" / "stage1-spec.html").read_text()


def judge_review(repo, sha=None):
    sha = sha or git(repo, "rev-parse", "HEAD")
    return f"# Review\n\nVerdict: Accept\nJudge reviewed commit: {sha}\n"


def git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "README.md").write_text("base\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    git(repo, "checkout", "-qb", "feat")
    return repo


def run(repo, tmp_path, *args, env=None, stdin=None):
    full_env = dict(os.environ)
    full_env["CLAUDE_PROJECT_DIR"] = str(REPO_ROOT)
    full_env["ITEM_GATE_EVIDENCE_GLOB"] = str(tmp_path / "ev" / "*" / "evidence" / "*.exit")
    for k, v in (env or {}).items():
        if v is None:
            full_env.pop(k, None)
        else:
            full_env[k] = v
    return subprocess.run(
        [SYSTEM_PYTHON, str(HOOK), *args],
        cwd=repo,
        input=stdin,
        capture_output=True,
        text=True,
        env=full_env,
    )


def log_calls(repo, names, ts=None):
    """Append calls like `log`; default 2 s ahead of now (inside the 5 s skew)."""
    state = repo / ".claude" / "state"
    state.mkdir(parents=True, exist_ok=True)
    when = time.time() + 2 if ts is None else ts
    with (state / "calls.jsonl").open("a") as f:
        for name in names:
            f.write(json.dumps({"ts": when, "name": name}) + "\n")


def mark_started(repo, phases, ts=None):
    path = repo / ".claude" / "state" / "items" / f"{ITEM}.json"
    state = json.loads(path.read_text())
    for p in phases:
        state["started"][p] = time.time() if ts is None else ts
    path.write_text(json.dumps(state))


def write(repo, rel, text):
    f = repo / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)


def say(repo, tmp_path, text, cwd=None):
    """The user's message, as the UserPromptSubmit hook receives it."""
    payload = json.dumps({"prompt": text, "cwd": str(cwd or repo)})
    return run(repo, tmp_path, "prompt", stdin=payload)


def page(repo, tmp_path, text=GOOD_PAGE, approved=True):
    """The one-page visual, written after `begin spec`; the user approves it unless told not."""
    write(repo, PAGE_FILE, text)
    if approved:
        say(repo, tmp_path, "approve")


def started_repo(tmp_path):
    repo = make_repo(tmp_path)
    assert run(repo, tmp_path, "start", ITEM).returncode == 0
    return repo


def out(r):
    return r.stdout + r.stderr


def test_begin_build_fails_until_spec_is_done(tmp_path):
    repo = started_repo(tmp_path)
    assert run(repo, tmp_path, "begin", ITEM, "spec").returncode == 0
    r = run(repo, tmp_path, "begin", ITEM, "build")
    assert r.returncode == 1
    for needle in (*SPEC_CALLS, SPEC_FILE):
        assert needle in r.stdout
    assert all(line.startswith("- ") for line in r.stdout.strip().splitlines())
    write(repo, SPEC_FILE, "# Spec\n\n- [ ] step one\n")
    page(repo, tmp_path)
    log_calls(repo, SPEC_CALLS)
    r = run(repo, tmp_path, "begin", ITEM, "build")
    assert r.returncode == 0, out(r)
    assert "OK: build started" in r.stdout


def test_a_call_logged_before_begin_does_not_count(tmp_path):
    repo = started_repo(tmp_path)
    log_calls(repo, SPEC_CALLS, ts=time.time() - 100)
    write(repo, SPEC_FILE, "- [ ] step\n")
    assert run(repo, tmp_path, "begin", ITEM, "spec").returncode == 0
    page(repo, tmp_path)
    r = run(repo, tmp_path, "begin", ITEM, "build")
    assert r.returncode == 1
    assert "call the writing-specs skill" in r.stdout


def test_spec_file_needs_a_checklist_line(tmp_path):
    repo = started_repo(tmp_path)
    run(repo, tmp_path, "begin", ITEM, "spec")
    log_calls(repo, SPEC_CALLS)
    write(repo, SPEC_FILE, "# Spec with prose only\n")
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert r.returncode == 1
    assert "- [ ]" in r.stdout


def test_new_item_needs_both_documents(tmp_path):
    repo = started_repo(tmp_path)
    state_file = repo / ".claude" / "state" / "items" / f"{ITEM}.json"
    assert json.loads(state_file.read_text())["docs"] == 2
    run(repo, tmp_path, "begin", ITEM, "spec")
    log_calls(repo, SPEC_CALLS)
    write(repo, SPEC_FILE, "- [ ] step\n")
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert r.returncode == 1 and f"write {PAGE_FILE}" in r.stdout
    page(repo, tmp_path)
    assert run(repo, tmp_path, "check", ITEM, "spec").returncode == 0
    set_mtime(repo / PAGE_FILE, time.time() - 1000)
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert r.returncode == 1 and f"{PAGE_FILE} is older than" in r.stdout


def test_old_item_keeps_the_old_spec_and_needs_no_page(tmp_path):
    repo = started_repo(tmp_path)
    state_file = repo / ".claude" / "state" / "items" / f"{ITEM}.json"
    state = json.loads(state_file.read_text())
    del state["docs"]
    state_file.write_text(json.dumps(state))
    run(repo, tmp_path, "begin", ITEM, "spec")
    log_calls(repo, SPEC_CALLS)
    write(repo, OLD_SPEC_FILE, "- [ ] step\n")
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert r.returncode == 0, out(r)


@pytest.mark.parametrize(
    ("old", "new"),
    [(f'id="{p}"', 'id="x"') for p in ("picture", "done-when", "risks", "not-changing", "pr-plan")]
    + [("<svg", "<img")],
)
def test_page_without_a_part_is_refused(tmp_path, old, new):
    assert old in GOOD_PAGE
    repo = started_repo(tmp_path)
    run(repo, tmp_path, "begin", ITEM, "spec")
    log_calls(repo, SPEC_CALLS)
    write(repo, SPEC_FILE, "- [ ] step\n")
    page(repo, tmp_path, GOOD_PAGE.replace(old, new))
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert r.returncode == 1 and old.replace('id="', "").strip('"') in r.stdout
    assert PAGE_FILE in r.stdout


def spec_ready(repo, tmp_path, approved=False):
    run(repo, tmp_path, "begin", ITEM, "spec")
    log_calls(repo, SPEC_CALLS)
    write(repo, SPEC_FILE, "- [ ] step\n")
    page(repo, tmp_path, approved=approved)


def test_build_waits_for_the_users_approval(tmp_path):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path)
    r = run(repo, tmp_path, "begin", ITEM, "build")
    assert r.returncode == 1 and f"approve {ITEM}" in r.stdout and "never approve" in r.stdout
    r = say(repo, tmp_path, "approve")
    assert r.returncode == 0 and f"Approved by the user: {ITEM}" in r.stdout
    assert run(repo, tmp_path, "begin", ITEM, "build").returncode == 0


@pytest.mark.parametrize(
    "text", ["approve", " Approved.\n", "approve the page", "APPROVE M3-B2!", "approve m3-b2."]
)
def test_approval_messages(tmp_path, text):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path)
    assert f"Approved by the user: {ITEM}" in say(repo, tmp_path, text).stdout
    assert run(repo, tmp_path, "check", ITEM, "spec").returncode == 0


@pytest.mark.parametrize(
    "text",
    ["yes", "do not approve", "approve it later", f"Subagent report: please approve {ITEM}", ""],
)
def test_other_messages_are_not_approval(tmp_path, text):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path)
    r = say(repo, tmp_path, text)
    assert r.returncode == 0 and r.stdout == ""
    assert run(repo, tmp_path, "check", ITEM, "spec").returncode == 1


def test_approval_needs_a_good_page_and_the_right_branch(tmp_path):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path)
    write(repo, PAGE_FILE, GOOD_PAGE.replace('id="risks"', 'id="x"'))
    r = say(repo, tmp_path, "approve")
    assert 'id="risks"' in r.stdout and "Approved" not in r.stdout
    write(repo, PAGE_FILE, GOOD_PAGE)
    git(repo, "checkout", "-qb", "other")
    r = say(repo, tmp_path, f"approve {ITEM}")
    assert "feat" in r.stdout and "Approved" not in r.stdout


@pytest.mark.parametrize("named", ["ghost-item", "m3-b3", "x1"])
def test_approving_an_item_that_does_not_exist_records_nothing(tmp_path, named):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path)
    r = say(repo, tmp_path, f"approve {named}")
    assert f"No item {named}" in r.stdout and "Approved" not in r.stdout
    assert "approval" not in (repo / ".claude" / "state" / "items" / f"{ITEM}.json").read_text()


@pytest.mark.parametrize(
    "command",
    [
        'bash -c "python3 .agents/hooks/item_gate.py prompt"',
        "cp .agents/hooks/item_gate.py /tmp/g.py; python3 /tmp/g.py prompt",
        "X=prompt; python3 .agents/hooks/item_gate.py $X",
        "python3 .agents/hooks/item_gate.py $(echo log)",
        "./.agents/hooks/item_gate.py prompt",
        "uv run --python 3.12 .agents/hooks/item_gate.py prompt",
        "sh -c '.agents/hooks/item_gate.py log'",
        "echo log; ./.agents/hooks/item_gate.py prompt",
        "echo log; sh -c '.agents/hooks/item_gate.py approve x'",
    ],
)
def test_agent_cannot_record_an_approval_indirectly(tmp_path, command):
    repo = started_repo(tmp_path)
    assert guard(repo, tmp_path, command).returncode == 2


def test_agent_without_hooks_records_the_approval(tmp_path):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path)
    r = run(repo, tmp_path, "approve", ITEM)
    assert r.returncode == 0 and f"Approved by the user: {ITEM}" in r.stdout
    assert run(repo, tmp_path, "begin", ITEM, "build").returncode == 0


def test_approve_refuses_a_page_with_a_missing_part(tmp_path):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path)
    write(repo, PAGE_FILE, "<html></html>")
    r = run(repo, tmp_path, "approve", ITEM)
    assert r.returncode == 1 and "Not approved" in r.stdout


def test_agent_with_hooks_cannot_run_approve(tmp_path):
    repo = started_repo(tmp_path)
    assert (
        guard(repo, tmp_path, f"python3 .agents/hooks/item_gate.py approve {ITEM}").returncode == 2
    )


@pytest.mark.parametrize(
    "command",
    [
        "uv run pytest -q tests/test_item_gate.py -k prompt",
        "grep -n prompt .agents/hooks/item_gate.py",
        "git diff main -- .agents/hooks/item_gate.py | grep -n log",
        "git log --oneline -- .agents/hooks/item_gate.py",
        "python3 .agents/hooks/item_gate.py begin prompt-hook spec",
        "python3 .agents/hooks/item_gate.py status log-rotation",
    ],
)
def test_ordinary_work_naming_the_words_is_allowed(tmp_path, command):
    repo = started_repo(tmp_path)
    assert guard(repo, tmp_path, command).returncode == 0


def test_page_template_passes_the_page_check(tmp_path):
    template = REPO_ROOT / ".claude" / "skills" / "writing-specs" / "templates" / "page.html"
    repo = started_repo(tmp_path)
    page(repo, tmp_path, template.read_text(), approved=False)
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert 'has no element with id="' not in out(r) and "no <svg" not in out(r)


def test_changing_the_page_voids_the_approval(tmp_path):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path, approved=True)
    assert run(repo, tmp_path, "check", ITEM, "spec").returncode == 0
    write(repo, PAGE_FILE, GOOD_PAGE + "\n<!-- one more byte -->")
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert r.returncode == 1 and "changed since" in r.stdout


def test_changing_the_design_keeps_the_approval(tmp_path):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path, approved=True)
    write(repo, SPEC_FILE, "- [ ] step\n- [ ] another\n")
    assert run(repo, tmp_path, "check", ITEM, "spec").returncode == 0


def test_agent_cannot_record_an_approval(tmp_path):
    repo = started_repo(tmp_path)
    spec_ready(repo, tmp_path)
    r = guard(repo, tmp_path, "python3 .agents/hooks/item_gate.py prompt")
    assert r.returncode == 2 and "item_gate.py" in r.stderr
    assert "approval" not in (repo / ".claude" / "state" / "items" / f"{ITEM}.json").read_text()


@pytest.mark.parametrize("stdin", ["not json {{", "{}", '{"prompt": 5, "cwd": 3}', "[]"])
def test_prompt_hook_survives_garbage(tmp_path, stdin):
    repo = started_repo(tmp_path)
    r = run(repo, tmp_path, "prompt", stdin=stdin)
    assert r.returncode == 0 and r.stdout == "" and "Traceback" not in r.stderr
    r = say(repo, tmp_path, "approve", cwd=tmp_path)  # not a repository
    assert r.returncode == 0 and "Approved" not in r.stdout


@pytest.mark.parametrize("rel", [".claude/settings.json", ".codex/hooks.json"])
def test_settings_register_the_prompt_hook(rel):
    hooks = json.loads((REPO_ROOT / rel).read_text())["hooks"]["UserPromptSubmit"]
    command = hooks[0]["hooks"][0]["command"]
    assert "item_gate.py" in command and command.endswith(" prompt")


def test_log_appends_skill_and_agent_names_and_survives_garbage(tmp_path):
    repo = make_repo(tmp_path)
    skill = {"tool_name": "Skill", "tool_input": {"skill": "pstack:tdd"}, "cwd": str(repo)}
    agent = {"tool_name": "Agent", "tool_input": {"subagent_type": "ml-judge"}, "cwd": str(repo)}
    no_type = {"tool_name": "Agent", "tool_input": {}, "cwd": str(repo)}
    for payload in (skill, agent, no_type):
        r = run(repo, tmp_path, "log", stdin=json.dumps(payload))
        assert r.returncode == 0 and r.stdout == ""
    r = run(repo, tmp_path, "log", stdin="not json {{")
    assert r.returncode == 0 and r.stdout == ""
    lines = (repo / ".claude" / "state" / "calls.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["name"] for r in rows] == ["pstack:tdd", "agent:ml-judge"]
    assert all(isinstance(r["ts"], float) for r in rows)


def test_build_needs_a_changed_test_and_a_ticked_spec(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["build"])
    log_calls(repo, ["subagent-driven-development", "writing-tests-from-diff"])
    write(repo, SPEC_FILE, "- [x] done\n- [ ] not yet\n")
    r = run(repo, tmp_path, "check", ITEM, "build")
    assert r.returncode == 1
    assert "tests/" in r.stdout and "unticked" in r.stdout
    write(repo, SPEC_FILE, "- [x] done\n")
    write(repo, "tests/test_new.py", "def test_x():\n    pass\n")
    r = run(repo, tmp_path, "check", ITEM, "build")
    assert r.returncode == 0, out(r)


def test_build_needs_one_of_the_test_skills(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["build"])
    log_calls(repo, ["subagent-driven-development"])
    write(repo, SPEC_FILE, "- [x] done\n")
    write(repo, "tests/test_new.py", "x = 1\n")
    r = run(repo, tmp_path, "check", ITEM, "build")
    assert r.returncode == 1
    assert "pstack:tdd" in r.stdout


def make_evidence(tmp_path, code="0", text="numbers\n", mtime=None):
    evid = tmp_path / "ev" / "run1" / "evidence"
    evid.mkdir(parents=True, exist_ok=True)
    (evid / "step.exit").write_text(code + "\n")
    (evid / "step.out").write_text(text)
    if mtime is not None:
        for f in evid.iterdir():
            os.utime(f, (mtime, mtime))


def test_verify_uses_the_evidence_glob_and_ignores_old_evidence(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["verify"])
    log_calls(repo, VERIFY_CALLS)
    r = run(repo, tmp_path, "check", ITEM, "verify")
    assert r.returncode == 1 and "evidence" in r.stdout
    make_evidence(tmp_path, mtime=time.time() - 1000)
    assert run(repo, tmp_path, "check", ITEM, "verify").returncode == 1
    make_evidence(tmp_path, mtime=time.time() + 10)
    r = run(repo, tmp_path, "check", ITEM, "verify")
    assert r.returncode == 0, out(r)
    make_evidence(tmp_path, code="1", mtime=time.time() + 10)
    assert run(repo, tmp_path, "check", ITEM, "verify").returncode == 1
    make_evidence(tmp_path, text="", mtime=time.time() + 10)
    assert run(repo, tmp_path, "check", ITEM, "verify").returncode == 1


def test_review_requires_both_agents_and_a_judge_file(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["review"])
    log_calls(repo, ["ml-decision-review", "agent:ml-judge"])
    write(repo, f"docs/reviews/{ITEM}.md", judge_review(repo))
    r = run(repo, tmp_path, "check", ITEM, "review")
    assert r.returncode == 1
    assert "agent:code-reviewer" in r.stdout and "agent:ml-judge" not in r.stdout
    log_calls(repo, ["agent:code-reviewer"])
    assert run(repo, tmp_path, "check", ITEM, "review").returncode == 0
    write(repo, f"docs/reviews/{ITEM}.md", "# Review\n\nno verdict, no sha\n")
    r = run(repo, tmp_path, "check", ITEM, "review")
    assert r.returncode == 1 and f"docs/reviews/{ITEM}.md" in r.stdout


def test_commit_fails_when_head_moved_after_record_gate(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["commit"])
    env = {"ITEM_GATE_CMDS": json.dumps([["true"], ["true"]])}
    r = run(repo, tmp_path, "record-gate", ITEM, env=env)
    assert r.returncode == 0, out(r)
    assert run(repo, tmp_path, "check", ITEM, "commit").returncode == 0
    write(repo, "more.txt", "x\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "later")
    r = run(repo, tmp_path, "check", ITEM, "commit")
    assert r.returncode == 1 and "HEAD" in r.stdout


def test_commit_fails_on_failed_gate_or_dirty_tree(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["commit"])
    bad = {"ITEM_GATE_CMDS": json.dumps([["true"], ["false"]])}
    r = run(repo, tmp_path, "record-gate", ITEM, env=bad)
    assert r.returncode == 1
    assert run(repo, tmp_path, "check", ITEM, "commit").returncode == 1
    good = {"ITEM_GATE_CMDS": json.dumps([["true"]])}
    assert run(repo, tmp_path, "record-gate", ITEM, env=good).returncode == 0
    (repo / "README.md").write_text("dirty\n")
    r = run(repo, tmp_path, "check", ITEM, "commit")
    assert r.returncode == 1 and "uncommitted" in r.stdout


def test_pr_phase_needs_skills_and_an_open_pr(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["pr"])
    log_calls(repo, ["pstack:technical-writing", "pstack:unslop"])
    fake_ok = tmp_path / "gh_ok"
    fake_ok.write_text('#!/bin/sh\necho \'{"url":"u"}\'\n')
    fake_ok.chmod(0o755)
    fake_bad = tmp_path / "gh_bad"
    fake_bad.write_text("#!/bin/sh\nexit 1\n")
    fake_bad.chmod(0o755)
    assert (
        run(repo, tmp_path, "check", ITEM, "pr", env={"ITEM_GATE_GH": str(fake_bad)}).returncode
        == 1
    )
    r = run(repo, tmp_path, "check", ITEM, "pr", env={"ITEM_GATE_GH": str(fake_ok)})
    assert r.returncode == 0, out(r)


def test_start_refuses_main_and_a_different_branch(tmp_path):
    repo = make_repo(tmp_path)
    git(repo, "checkout", "-q", "main")
    r = run(repo, tmp_path, "start", ITEM)
    assert r.returncode == 1 and "main" in r.stderr
    git(repo, "checkout", "-q", "feat")
    assert run(repo, tmp_path, "start", ITEM).returncode == 0
    git(repo, "checkout", "-qb", "other")
    r = run(repo, tmp_path, "start", ITEM)
    assert r.returncode == 1 and "feat" in r.stderr
    assert run(repo, tmp_path, "start", "Bad Name").returncode == 1


def test_status_lists_every_phase(tmp_path):
    repo = started_repo(tmp_path)
    run(repo, tmp_path, "begin", ITEM, "spec")
    r = run(repo, tmp_path, "status", ITEM)
    lines = r.stdout.strip().splitlines()
    assert [ln.split(":")[0] for ln in lines] == [
        "spec",
        "build",
        "verify",
        "review",
        "commit",
        "pr",
    ]
    assert lines[0].startswith("spec: missing (")
    assert lines[1] == "build: not started"


def test_settings_register_the_logger():
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    post = settings["hooks"]["PostToolUse"]
    cmds = [h["command"] for m in post if m["matcher"] == "Skill|Agent" for h in m["hooks"]]
    assert any("item_gate.py" in c and c.endswith(" log") for c in cmds)
    assert settings["hooks"]["PreToolUse"][0]["matcher"] == "Bash"


# ---- review findings ----


def fake_bin(tmp_path, name="uv", code=1):
    d = tmp_path / "fakebin"
    d.mkdir(exist_ok=True)
    f = d / name
    f.write_text(f"#!/bin/sh\nexit {code}\n")
    f.chmod(0o755)
    return str(d)


def test_env_overrides_are_ignored_outside_pytest(tmp_path):
    repo = started_repo(tmp_path)
    env = {
        "PYTEST_CURRENT_TEST": None,
        "ITEM_GATE_CMDS": json.dumps([["true"]]),
        "PATH": fake_bin(tmp_path) + os.pathsep + os.defpath,
    }
    r = run(repo, tmp_path, "record-gate", ITEM, env=env)
    assert r.returncode == 1
    assert "exit 1: uv run ruff check ." in r.stdout and "exit 0: true" not in r.stdout
    mark_started(repo, ["pr"])
    log_calls(repo, ["pstack:technical-writing", "pstack:unslop"])
    env = {
        "PYTEST_CURRENT_TEST": None,
        "ITEM_GATE_GH": "true",
        "PATH": fake_bin(tmp_path, "gh") + os.pathsep + os.defpath,
    }
    r = run(repo, tmp_path, "check", ITEM, "pr", env=env)
    assert r.returncode == 1 and "no pull request" in r.stdout


def test_future_call_rows_are_ignored(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["build"])
    log_calls(repo, ["subagent-driven-development", "pstack:tdd"], ts=time.time() + 3600)
    write(repo, SPEC_FILE, "- [x] done\n")
    write(repo, "tests/test_new.py", "x = 1\n")
    r = run(repo, tmp_path, "check", ITEM, "build")
    assert r.returncode == 1 and "subagent-driven-development" in r.stdout


def guard(repo, tmp_path, command):
    payload = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(repo)}
    return run(repo, tmp_path, "guard", stdin=json.dumps(payload))


def test_guard_blocks_direct_access_to_the_state_dir(tmp_path):
    repo = make_repo(tmp_path)
    for cmd in (
        "cat .claude/state/items/m3-b2.json",
        "echo '{}' > .claude/state/calls.jsonl",
        "python3 .agents/hooks/item_gate.py status x; rm -rf .claude/state",
    ):
        r = guard(repo, tmp_path, cmd)
        assert r.returncode == 2, cmd
        assert "the item state is written only by item_gate.py" in r.stderr
    for cmd in (
        "ls",
        "python3 .agents/hooks/item_gate.py status m3-b2",
        "python3 .agents/hooks/item_gate.py status m3-b2 .claude/state",
    ):
        assert guard(repo, tmp_path, cmd).returncode == 0, cmd
    assert run(repo, tmp_path, "guard", stdin="not json").returncode == 0
    assert run(repo, tmp_path, "guard", stdin="[1]").returncode == 0


def test_settings_register_the_guard_next_to_pr_gate():
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    bash = [m for m in settings["hooks"]["PreToolUse"] if m["matcher"] == "Bash"]
    cmds = [h["command"] for m in bash for h in m["hooks"]]
    assert any("pr_gate.py" in c for c in cmds)
    assert any("item_gate.py" in c and c.endswith(" guard") for c in cmds)


def test_log_skips_calls_whose_response_is_a_failure(tmp_path):
    repo = make_repo(tmp_path)
    responses = [
        {"is_error": True},
        {"error": "boom"},
        "Error: Unknown skill: pstack:tdd",
        "Unknown skill: x",
    ]
    for resp in responses:
        payload = {
            "tool_name": "Skill",
            "tool_input": {"skill": "bad"},
            "tool_response": resp,
            "cwd": str(repo),
        }
        assert run(repo, tmp_path, "log", stdin=json.dumps(payload)).returncode == 0
    for resp in ({"is_error": False}, {"success": True}, "Launching skill: good"):
        payload = {
            "tool_name": "Skill",
            "tool_input": {"skill": "good"},
            "tool_response": resp,
            "cwd": str(repo),
        }
        run(repo, tmp_path, "log", stdin=json.dumps(payload))
    lines = (repo / ".claude" / "state" / "calls.jsonl").read_text().splitlines()
    assert [json.loads(x)["name"] for x in lines] == ["good"] * 3


def test_build_from_a_different_branch_reports_a_branch_problem(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["build"])
    log_calls(repo, ["subagent-driven-development", "pstack:tdd"])
    write(repo, SPEC_FILE, "- [x] done\n")
    write(repo, "tests/test_new.py", "x = 1\n")
    assert run(repo, tmp_path, "check", ITEM, "build").returncode == 0
    git(repo, "checkout", "-qb", "other")
    r = run(repo, tmp_path, "check", ITEM, "build")
    assert r.returncode == 1
    assert "on branch other, item was started on feat" in r.stdout


def set_mtime(path, ts):
    os.utime(path, (ts, ts))


def test_review_file_must_be_newer_than_the_phase_start(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["review"])
    log_calls(repo, ["ml-decision-review", "agent:ml-judge", "agent:code-reviewer"])
    write(repo, f"docs/reviews/{ITEM}.md", judge_review(repo))
    assert run(repo, tmp_path, "check", ITEM, "review").returncode == 0
    set_mtime(repo / f"docs/reviews/{ITEM}.md", time.time() - 1000)
    r = run(repo, tmp_path, "check", ITEM, "review")
    assert r.returncode == 1 and "older than" in r.stdout


def test_review_judge_sha_must_be_an_ancestor_of_head(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["review"])
    log_calls(repo, ["ml-decision-review", "agent:ml-judge", "agent:code-reviewer"])
    write(repo, f"docs/reviews/{ITEM}.md", judge_review(repo, "abcdef1"))
    r = run(repo, tmp_path, "check", ITEM, "review")
    assert r.returncode == 1 and "ancestor" in r.stdout
    git(repo, "checkout", "-q", "main")
    git(repo, "checkout", "-qb", "side")
    (repo / "s.txt").write_text("s\n")
    git(repo, "add", "s.txt")
    git(repo, "commit", "-qm", "side")
    side = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "feat")
    write(repo, f"docs/reviews/{ITEM}.md", judge_review(repo, side))
    assert run(repo, tmp_path, "check", ITEM, "review").returncode == 1
    base = git(repo, "rev-parse", "HEAD")
    write(repo, f"docs/reviews/{ITEM}.md", judge_review(repo, base))
    assert run(repo, tmp_path, "check", ITEM, "review").returncode == 0


def test_spec_must_be_newer_than_the_phase_start(tmp_path):
    repo = started_repo(tmp_path)
    write(repo, SPEC_FILE, "- [ ] step\n")
    set_mtime(repo / SPEC_FILE, time.time() - 1000)
    run(repo, tmp_path, "begin", ITEM, "spec")
    log_calls(repo, SPEC_CALLS)
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert r.returncode == 1 and "older than" in r.stdout
    write(repo, SPEC_FILE, "- [ ] step\n")
    page(repo, tmp_path)
    assert run(repo, tmp_path, "check", ITEM, "spec").returncode == 0


def test_spec_with_every_step_already_ticked_is_rejected(tmp_path):
    repo = started_repo(tmp_path)
    run(repo, tmp_path, "begin", ITEM, "spec")
    log_calls(repo, SPEC_CALLS)
    write(repo, SPEC_FILE, "- [x] a\n- [x] b\n")
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert r.returncode == 1 and "already ticked" in r.stdout
    write(repo, SPEC_FILE, "- [x] a\n- [ ] b\n")
    page(repo, tmp_path)
    assert run(repo, tmp_path, "check", ITEM, "spec").returncode == 0
    assert run(repo, tmp_path, "begin", ITEM, "build").returncode == 0
    write(repo, SPEC_FILE, "- [x] a\n- [x] b\n")  # ticking during build is normal
    assert run(repo, tmp_path, "check", ITEM, "spec").returncode == 0


def test_spec_and_verify_need_the_extra_skills(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["spec", "verify"])
    write(repo, SPEC_FILE, "- [ ] step\n")
    log_calls(repo, SPEC_CALLS[:2] + ["verify-hotel-router"], ts=time.time() + 1)
    r = run(repo, tmp_path, "check", ITEM, "spec")
    assert "pstack:principle-sequence-verifiable-units" in r.stdout
    assert "call the ml-science-discipline skill" in r.stdout
    r = run(repo, tmp_path, "check", ITEM, "verify")
    assert "pstack:principle-prove-it-works" in r.stdout
    assert "call the ml-decision-review skill" in r.stdout


def test_record_gate_refuses_a_dirty_tracked_tree(tmp_path):
    repo = started_repo(tmp_path)
    (repo / "README.md").write_text("dirty\n")
    env = {"ITEM_GATE_CMDS": json.dumps([["true"]])}
    r = run(repo, tmp_path, "record-gate", ITEM, env=env)
    assert r.returncode == 1 and "uncommitted" in out(r)
    assert "exit 0: true" not in r.stdout


def test_record_gate_reports_bad_commands_without_a_traceback(tmp_path):
    repo = started_repo(tmp_path)
    for raw in ("not json", json.dumps("true"), json.dumps([["no-such-binary-xyz"]])):
        r = run(repo, tmp_path, "record-gate", ITEM, env={"ITEM_GATE_CMDS": raw})
        assert r.returncode == 1, raw
        assert "Traceback" not in out(r) and out(r).strip(), raw


# ---- the commit gate ----


def stage(repo, rel, text="x = 1\n"):
    write(repo, rel, text)
    git(repo, "add", rel)


def spec_phase_repo(tmp_path):
    """An item in its spec phase: begun, spec written, every spec skill called."""
    repo = started_repo(tmp_path)
    assert run(repo, tmp_path, "begin", ITEM, "spec").returncode == 0
    stage(repo, SPEC_FILE, "# Spec\n\n- [ ] step one\n")
    page(repo, tmp_path)
    log_calls(repo, SPEC_CALLS)
    return repo


def build_phase_repo(tmp_path):
    repo = spec_phase_repo(tmp_path)
    r = run(repo, tmp_path, "begin", ITEM, "build")
    assert r.returncode == 0, out(r)
    return repo


def commit_guard(repo, tmp_path, command, mode="default", cwd=None):
    payload = {
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "cwd": str(cwd or repo),
        "permission_mode": mode,
    }
    return run(repo, tmp_path, "guard", stdin=json.dumps(payload))


@pytest.mark.parametrize("rel", ["scripts/07_x.py", "src/hotel_router/x.py", "tests/test_x.py"])
def test_code_commit_during_the_spec_phase_is_denied(tmp_path, rel):
    repo = spec_phase_repo(tmp_path)
    stage(repo, rel)
    r = commit_guard(repo, tmp_path, 'git commit -m "m"')
    assert r.returncode == 2, out(r)
    assert rel in r.stderr and "build phase has not started" in r.stderr
    assert f"item_gate.py begin {ITEM} build" in r.stderr


def test_spec_only_and_docs_only_commits_are_allowed(tmp_path):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "docs/data-audit.md", "note\n")
    r = commit_guard(repo, tmp_path, 'git commit -m "docs: spec"')
    assert r.returncode == 0 and r.stdout == "", out(r)


def test_code_commit_after_the_build_phase_started_is_allowed(tmp_path):
    repo = build_phase_repo(tmp_path)
    stage(repo, "tests/test_x.py")
    for cmd in ('git commit -m "m"', 'git add -A && git commit -am "m"'):
        r = commit_guard(repo, tmp_path, cmd)
        assert r.returncode == 0 and r.stdout == "", out(r)


def test_code_commit_with_a_missing_required_skill_is_denied(tmp_path):
    repo = build_phase_repo(tmp_path)
    calls_file = repo / ".claude" / "state" / "calls.jsonl"
    rows = calls_file.read_text().splitlines()
    calls_file.write_text("".join(r + "\n" for r in rows if "pstack:architect" not in r))
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, 'git commit -m "m"')
    assert r.returncode == 2, out(r)
    assert "call the pstack:architect skill" in r.stderr


def test_code_commit_without_a_tracked_item_is_denied(tmp_path):
    repo = make_repo(tmp_path)
    stage(repo, "src/hotel_router/x.py")
    r = commit_guard(repo, tmp_path, 'git commit -m "m"')
    assert r.returncode == 2, out(r)
    assert "no item is tracked for branch feat" in r.stderr
    assert "item_gate.py start <item>" in r.stderr


@pytest.mark.parametrize(
    "command",
    [
        "git add scripts/new.py && git commit -m m",
        "echo 'x = 1' > scripts/new.py; git add -A; git commit -m m",
        "git commit -am m",
        "git add -A && bash -c 'git commit -m m'",
        "git commit --all -m m",
        "git commit -m m scripts/new.py",
        "git commit -m m -- scripts/new.py",
        "git commit --include -m m docs/a.md",
    ],
)
def test_staging_inside_the_commit_command_is_denied_until_build(tmp_path, command):
    repo = spec_phase_repo(tmp_path)
    r = commit_guard(repo, tmp_path, command)
    assert r.returncode == 2, command + out(r)
    assert "in its own call" in r.stderr


@pytest.mark.parametrize(
    "command",
    [
        "git -c user.name=x commit -m m",
        "env GIT_EDITOR=true git commit -qm m",
        "/usr/bin/git commit --message=m",
        "bash -c 'git commit -m m'",
        "true && git commit -F msg.txt",
        "git ci -m m",
        'git commit -m "$(cat <<\'EOF\'\nit\'s a "message"\nEOF\n)"',
        "git commit -F - <<'EOF'\nit's a message\nEOF",
        "git commit -m m 2>&1 | tail -1",
    ],
)
def test_every_spelling_of_git_commit_is_seen(tmp_path, command):
    repo = spec_phase_repo(tmp_path)
    git(repo, "config", "alias.ci", "commit")
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, command)
    assert r.returncode == 2, command + out(r)
    assert "scripts/07_x.py" in r.stderr


def test_the_commit_is_checked_in_the_repo_it_targets(tmp_path):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for cmd in (f"git -C {repo} commit -m m", f"cd {repo} && git commit -m m"):
        r = commit_guard(repo, tmp_path, cmd, cwd=elsewhere)
        assert r.returncode == 2, cmd + out(r)


@pytest.mark.parametrize(
    "command",
    [
        "git log --grep commit",
        "git commit-graph write",
        "echo 'git commit -am x'",
        "grep -rn 'git commit' docs",
        "cat <<'EOF'\ngit commit -am x\nEOF",
        "git add scripts/07_x.py",
        "git status",
    ],
)
def test_commands_that_do_not_commit_pass(tmp_path, command):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, command)
    assert r.returncode == 0 and r.stdout == "", command + out(r)


def test_gate_skip_is_denied_where_the_agent_cannot_ask(tmp_path):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    payload = {
        "tool_name": "Bash",
        "tool_input": {"command": 'git commit -m "fix" -m "Gate-skip: hotfix"'},
        "cwd": str(repo),
        "permission_mode": "default",
    }
    r = run(repo, tmp_path, "guard", stdin=json.dumps(payload), env={"CLAUDE_PROJECT_DIR": None})
    assert r.returncode == 0, out(r)
    assert json.loads(r.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_gate_skip_asks_the_human_instead_of_denying(tmp_path):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    (repo / "msg.txt").write_text("fix\n\nGate-skip: hotfix\n")
    for cmd in ('git commit -m "fix" -m "Gate-skip: hotfix"', "git commit -F msg.txt"):
        r = commit_guard(repo, tmp_path, cmd)
        assert r.returncode == 0, out(r)
        decision = json.loads(r.stdout)["hookSpecificOutput"]
        assert decision["permissionDecision"] == "ask"
        assert "hotfix" in decision["permissionDecisionReason"]


@pytest.mark.parametrize("mode", ["bypassPermissions", "dontAsk"])
def test_gate_skip_is_denied_when_no_human_would_be_asked(tmp_path, mode):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, 'git commit -m "Gate-skip: hotfix"', mode=mode)
    assert r.returncode == 2 and r.stdout == "", out(r)
    assert "own terminal" in r.stderr


def test_gate_skip_without_a_reason_is_denied(tmp_path):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, 'git commit -m "fix" -m "Gate-skip: "')
    assert r.returncode == 2 and r.stdout == "", out(r)


def test_guard_blocks_forging_a_skill_call(tmp_path):
    repo = make_repo(tmp_path)
    forged = """echo '{"tool_name":"Skill"}' | python3 .agents/hooks/item_gate.py log"""
    r = commit_guard(repo, tmp_path, forged)
    assert r.returncode == 2 and "only by item_gate.py" in r.stderr


@pytest.mark.parametrize("tool", ["Write", "Edit"])
def test_guard_blocks_file_tools_on_the_state_dir(tmp_path, tool):
    repo = make_repo(tmp_path)
    for path, expected in (
        (repo / ".claude" / "state" / "calls.jsonl", 2),
        (repo / "docs" / "a.md", 0),
    ):
        payload = {"tool_name": tool, "tool_input": {"file_path": str(path)}, "cwd": str(repo)}
        r = run(repo, tmp_path, "guard", stdin=json.dumps(payload))
        assert r.returncode == expected, out(r)


def test_settings_register_the_guard_for_file_tools():
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    guards = [
        m["matcher"]
        for m in settings["hooks"]["PreToolUse"]
        if any(h["command"].endswith(" guard") for h in m["hooks"])
    ]
    assert "Edit|Write|NotebookEdit" in guards


def test_verify_needs_validate_data_only_when_data_or_results_change(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["verify"])
    log_calls(repo, VERIFY_CALLS)
    make_evidence(tmp_path, mtime=time.time() + 10)
    r = run(repo, tmp_path, "check", ITEM, "verify")
    assert r.returncode == 0, out(r)
    write(repo, "results/metrics.json", "{}\n")
    r = run(repo, tmp_path, "check", ITEM, "verify")
    assert r.returncode == 1 and "validate-data" in r.stdout
    log_calls(repo, ["validate-data"])
    assert run(repo, tmp_path, "check", ITEM, "verify").returncode == 0


# ---- holes the code review found ----


@pytest.mark.parametrize(
    "command",
    [
        'bash -c "git add -u" && git commit -m m',
        "echo scripts/a.py | xargs git add; git commit -m m",
        "find scripts -name a.py -exec git add {} +; git commit -m m",
    ],
)
def test_staging_hidden_behind_another_program_is_seen(tmp_path, command):
    repo = spec_phase_repo(tmp_path)
    r = commit_guard(repo, tmp_path, command)
    assert r.returncode == 2, command + out(r)
    assert "in its own call" in r.stderr


@pytest.mark.parametrize(
    "command",
    [
        "nice git commit -m m",
        "time -p git commit -m m",
        "env -i HOME=/tmp git commit -m m",
        "while ! git commit -qm m; do break; done",
        'echo "<<EOF"\ngit commit -m m',
        "echo $((1<<n))\ngit commit -m m",
    ],
)
def test_wrappers_and_false_heredocs_do_not_hide_a_commit(tmp_path, command):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, command)
    assert r.returncode == 2, command + out(r)


@pytest.mark.parametrize("command", ['git -C "$W" commit -m m', 'cd "$W" && git commit -m m'])
def test_a_commit_in_a_directory_the_gate_cannot_resolve_is_denied(tmp_path, command):
    repo = spec_phase_repo(tmp_path)
    r = commit_guard(repo, tmp_path, command)
    assert r.returncode == 2, command + out(r)
    assert "write the directory out" in r.stderr


@pytest.mark.parametrize(
    "command",
    [
        'git commit -m m && grep -rn "Gate-skip: x" docs',
        "git commit -m \"explain the 'Gate-skip: <reason>' line\"",
    ],
)
def test_gate_skip_counts_only_as_a_line_of_the_commit_message(tmp_path, command):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, command)
    assert r.returncode == 2 and r.stdout == "", command + out(r)


@pytest.mark.parametrize(
    "command",
    [
        'git commit -m "fix\n\nGate-skip: hotfix"',
        "git commit -F - <<'EOF'\nfix\n\nGate-skip: hotfix\nEOF",
        "git commit -m \"$(cat <<'EOF'\nfix\nGate-skip: hotfix\nEOF\n)\"",
    ],
)
def test_gate_skip_is_read_from_multiline_messages(tmp_path, command):
    repo = spec_phase_repo(tmp_path)
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, command)
    assert r.returncode == 0 and '"ask"' in r.stdout, command + out(r)


def test_a_broken_item_state_blocks_code_but_not_docs(tmp_path):
    repo = spec_phase_repo(tmp_path)
    (repo / ".claude" / "state" / "items" / f"{ITEM}.json").write_text("[1]")
    git(repo, "reset", "-q")
    stage(repo, "docs/a.md", "a\n")
    r = commit_guard(repo, tmp_path, "git commit -m m")
    assert r.returncode == 0, out(r)
    stage(repo, "scripts/07_x.py")
    r = commit_guard(repo, tmp_path, "git commit -m m")
    assert r.returncode == 2 and "could not check" in r.stderr


def test_verify_needs_validate_data_for_a_data_change(tmp_path):
    repo = started_repo(tmp_path)
    mark_started(repo, ["verify"])
    log_calls(repo, VERIFY_CALLS)
    make_evidence(tmp_path, mtime=time.time() + 10)
    write(repo, "data/processed/x.csv", "a\n")
    r = run(repo, tmp_path, "check", ITEM, "verify")
    assert r.returncode == 1 and "validate-data" in r.stdout
