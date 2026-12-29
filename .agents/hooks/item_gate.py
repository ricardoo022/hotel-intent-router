#!/usr/bin/env python3
"""Per-item phase gate: an item moves through spec, build, verify, review, commit, pr in order.

State lives in <repo>/.claude/state/ (gitignored):
  calls.jsonl        one line per Skill/Agent tool call: {"ts": float, "name": str}
  items/<item>.json  {"item", "branch", "started": {phase: ts}, "gate": {"sha", "ok"}, "board",
                       "docs"}
                     docs 2 = design in docs/design-docs/ + page in docs/product-specs/
  board/<item>.jsonl passed phases for item_board.py (see nudge_board), which shows them on Kanvas

Subcommands: log (PostToolUse), prompt (UserPromptSubmit), guard (PreToolUse), start, begin,
check, record-gate, status.
`begin <item> <phase>` refuses while any earlier phase is not done; a phase counts a skill or
agent call only if it happened after `begin` for that phase. pr_gate.py also calls missing().
`guard` also denies a `git commit` that carries code or tests unless the branch's item has a
passing spec phase and a started build phase. A `Gate-skip: <reason>` line in the message turns
that deny into a question to the human.
Runs on the system python3 (3.9 on macOS): stdlib only, no 3.10+ syntax.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

PHASES = ["spec", "build", "verify", "review", "commit", "pr"]
ITEM_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
# Same patterns as pr_gate.py (kept as copies so the two hooks stay independent).
JUDGE_LINE = re.compile(r"judge reviewed commit:\s*`?([0-9a-f]{7,40})\b", re.I)
VERDICT = re.compile(r"\b(?:Accept|Revise)\b")
CHECKBOX = re.compile(r"^\s*- \[[ xX]\]", re.M)
UNTICKED = re.compile(r"^\s*- \[ \]", re.M)

SPEC_CALLS = [
    "writing-specs",
    "pstack:architect",
    "ml-decision-review",
    "pstack:principle-sequence-verifiable-units",
    "ml-science-discipline",
]
BUILD_CALLS = ["subagent-driven-development"]
BUILD_ANY = ["pstack:tdd", "writing-tests-from-diff"]
VERIFY_CALLS = ["verify-hotel-router", "pstack:principle-prove-it-works", "ml-decision-review"]
DATA_PATHS = ("data/", "results/")  # a change here also needs validate-data in verify
REVIEW_CALLS = ["ml-decision-review", "agent:ml-judge", "agent:code-reviewer"]
PR_CALLS = ["pstack:technical-writing", "pstack:unslop"]
CLOCK_SKEW = 5  # seconds: calls.jsonl rows stamped later than now + this are forged or broken
STATE_WRITE_MSG = "the item state is written only by item_gate.py"
SOLE_INVOCATION = re.compile(r"^\s*(?:python3?\s+)?\S*item_gate\.py(?:\s+[^;&|<>`$()\n]*)?\s*$")
# git commit gate: what counts as code, and how a command line can reach `git commit`.
COMMIT_PATHS = ("scripts/", "src/hotel_router/", "tests/")
PUNCTUATION = "();<>|&\n"
HEREDOC = re.compile(r"(?<!<)<<-?[ \t]*(['\"]?)([A-Za-z_][\w-]*)\1")
ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")
WRAPPERS = set("env command exec nohup time nice sudo then do else if while until ! {".split())
SHELLS = {"bash", "sh", "zsh"}
GIT_VALUE_OPTS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"}
INDEX_COMMANDS = set("add rm mv stage apply reset restore checkout stash update-index".split())
STAGING_LONG = {"--all", "--include", "--only", "--patch", "--interactive", "--pathspec-from-file"}
VALUE_LONG = set(
    "--message --file --author --date --reuse-message --reedit-message --template "
    "--fixup --squash --trailer --cleanup".split()
)
GATE_SKIP = re.compile(r"^[ \t]*Gate-skip:[ \t]*(\S[^\n]*)", re.M)  # a whole message line
ITEM_ID = r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?"  # never ends in "." so "approve m3-b2." works
APPROVAL = re.compile(rf"^approved?(?:\s+(?:it|this|the page|({ITEM_ID})))?[.!]?$", re.I)
UNASKABLE_MODES = ("bypassPermissions", "dontAsk")
DEFAULT_GATE = [
    ["uv", "run", "ruff", "check", "."],
    ["uv", "run", "ruff", "format", "--check", "."],
    ["uv", "run", "pytest", "-q"],
]


def env_override(name, default=None):
    """Test-only knobs: honoured just while pytest runs, so a shell env var cannot fake a gate."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return os.environ.get(name, default)
    return default


def run_git(repo, *args):
    r = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def repo_root(cwd=None):
    code, top = run_git(cwd or os.getcwd(), "rev-parse", "--show-toplevel")
    if code != 0:
        raise RuntimeError("not inside a git repository")
    return Path(top)


def current_branch(repo):
    return run_git(repo, "rev-parse", "--abbrev-ref", "HEAD")[1]


def head_sha(repo):
    return run_git(repo, "rev-parse", "HEAD")[1]


def state_dir(repo):
    return Path(repo) / ".claude" / "state"


def item_path(repo, item):
    return state_dir(repo) / "items" / (item + ".json")


def load(repo, item):
    return json.loads(item_path(repo, item).read_text())


def save(repo, item, state):
    path = item_path(repo, item)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n")


def calls(repo):
    path = state_dir(repo) / "calls.jsonl"
    rows = []
    if not path.is_file():
        return rows
    latest = time.time() + CLOCK_SKEW
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            ts = float(row["ts"])
            if ts <= latest:
                rows.append({"ts": ts, "name": str(row["name"])})
        except (ValueError, KeyError, TypeError):
            continue
    return rows


def call_problems(repo, phase, since, required, any_of=()):
    names = set(c["name"] for c in calls(repo) if c["ts"] >= since)
    out = [
        f"{phase}: call the {n} skill after starting this phase" for n in required if n not in names
    ]
    if any_of and not names.intersection(any_of):
        out.append("{}: call the {} skill".format(phase, " or ".join(any_of)))
    return out


def merge_base(repo):
    for ref in ("main", "origin/main"):
        code, base = run_git(repo, "merge-base", ref, "HEAD")
        if code == 0 and base:
            return base
    return None


def changed_paths(repo, head=None):
    base = merge_base(repo)
    if base is None:
        return None
    if head is None:
        paths = set(run_git(repo, "diff", "--name-only", base)[1].splitlines())
        paths.update(run_git(repo, "ls-files", "--others", "--exclude-standard")[1].splitlines())
    else:
        paths = set(run_git(repo, "diff", "--name-only", base, head)[1].splitlines())
    return paths


PAGE_PARTS = ["picture", "done-when", "risks", "not-changing", "pr-plan"]


def spec_rel(repo, item):
    """An item started with `docs: 2` keeps its design in docs/design-docs/, an old one in specs."""
    try:
        new = load(repo, item).get("docs") == 2
    except (OSError, ValueError):
        new = False
    return f"docs/design-docs/{item}.md" if new else f"docs/superpowers/specs/{item}.md"


def spec_file(repo, item):
    return Path(repo) / spec_rel(repo, item)


def page_rel(item):
    return f"docs/product-specs/{item}.html"


def page_file(repo, item):
    return Path(repo) / page_rel(item)


class PageParts(HTMLParser):
    """The ids on the page, and whether the `picture` element holds an <svg."""

    def __init__(self):
        super().__init__()
        self.ids, self.svg, self.holder, self.depth = set(), False, None, 0

    def handle_starttag(self, tag, attrs):
        ident = dict(attrs).get("id")
        if self.holder and tag == self.holder:
            self.depth += 1
        elif ident == "picture" and not self.holder:
            self.holder, self.depth = tag, 1
        elif self.holder and tag == "svg":
            self.svg = True
        if ident:
            self.ids.add(ident)

    def handle_endtag(self, tag):
        if self.holder and tag == self.holder:
            self.depth -= 1
            self.holder = self.holder if self.depth else None


def page_problems(repo, item):
    rel, f = page_rel(item), page_file(repo, item)
    if not f.is_file():
        return [f"spec: write {rel} (the one-page visual for the user)"]
    parts = PageParts()
    parts.feed(f.read_text())
    out = [f'spec: {rel} has no element with id="{p}"' for p in PAGE_PARTS if p not in parts.ids]
    if "picture" in parts.ids and not parts.svg:
        out.append(f'spec: {rel}: the element with id="picture" has no <svg')
    return out


def evidence_glob():
    default = os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "hotel-router-verify/*/evidence/*.exit"
    )
    return env_override("ITEM_GATE_EVIDENCE_GLOB", default)


def older_than(path, since):
    return path.stat().st_mtime < since


def page_hash(repo, item):
    return hashlib.sha256(page_file(repo, item).read_bytes()).hexdigest()


def approval_problem(repo, item, state):
    """None when the user approved the page as it is now; else what to do."""
    ask = (
        f"show {page_rel(item)} to the user and wait for them to type `approve {item}` "
        "(never approve on your own; run-item says who records it)"
    )
    approved = (state.get("approval") or {}).get("sha256")
    if not approved:
        return f"spec: the user has not approved {page_rel(item)}: {ask}"
    if approved != page_hash(repo, item):
        return f"spec: {page_rel(item)} changed since the user approved it: {ask}"
    return None


def spec_problems(repo, item, state, since):
    out = call_problems(repo, "spec", since, SPEC_CALLS)
    rel = spec_rel(repo, item)
    f = spec_file(repo, item)
    if not f.is_file():
        out.append(f"spec: write {rel}")
    else:
        text = f.read_text()
        if older_than(f, since):
            out.append(
                f"spec: {rel} is older than the start of this phase (write it after `begin`)"
            )
        if not CHECKBOX.search(text):
            out.append(f"spec: {rel} has no checklist line (`- [ ] step`)")
        elif "build" not in state.get("started", {}) and not UNTICKED.search(text):
            out.append(
                f"spec: {rel} has every step already ticked (a fresh spec has `- [ ]` steps)"
            )
    if state.get("docs") == 2:
        out.extend(page_problems(repo, item))
        if not out:
            out.extend(filter(None, [approval_problem(repo, item, state)]))
        pf = page_file(repo, item)
        if pf.is_file() and older_than(pf, since):
            out.append(f"spec: {page_rel(item)} is older than the start of this phase")
    return out


def build_problems(repo, item, state, since, head=None, branch=None):
    out = call_problems(repo, "build", since, BUILD_CALLS, BUILD_ANY)
    branch = branch or current_branch(repo)
    if branch != state.get("branch"):
        out.append(
            "build: on branch {}, item was started on {}".format(branch, state.get("branch"))
        )
    paths = changed_paths(repo, head)
    if paths is None:
        out.append("build: no main ref to diff against")
    elif not any(p.startswith("tests/") for p in paths):
        out.append("build: no file under tests/ differs from main (write the tests first)")
    f = spec_file(repo, item)
    if f.is_file() and UNTICKED.search(f.read_text()):
        out.append("build: spec still has unticked `- [ ]` steps")
    return out


def verify_problems(repo, since, head=None):
    required = list(VERIFY_CALLS)
    if any(p.startswith(DATA_PATHS) for p in changed_paths(repo, head) or ()):
        required.append("validate-data")
    out = call_problems(repo, "verify", since, required)
    for code_file in glob.glob(evidence_glob()):
        p = Path(code_file)
        try:
            ok = (
                p.read_text().strip() == "0"
                and p.with_suffix(".out").stat().st_size > 0
                and p.stat().st_mtime >= since
            )
        except OSError:
            continue
        if ok:
            return out
    out.append(
        "verify: no fresh evidence (a capture.sh step that exited 0, printed output, "
        "and ran after this phase began)"
    )
    return out


def judge_sha_ok(repo, text, head):
    for sha in JUDGE_LINE.findall(text):
        if run_git(repo, "merge-base", "--is-ancestor", sha, head)[0] == 0:
            return True
    return False


def review_problems(repo, item, since, head):
    out = call_problems(repo, "review", since, REVIEW_CALLS)
    rel = f"docs/reviews/{item}.md"
    f = Path(repo) / rel
    if not f.is_file():
        out.append(f"review: write {rel}")
    else:
        text = f.read_text()
        if older_than(f, since):
            out.append(f"review: {rel} is older than the start of this phase")
        if not (VERDICT.search(text) and JUDGE_LINE.search(text)):
            out.append(f"review: {rel} needs a verdict and a `Judge reviewed commit: <sha>` line")
        elif not judge_sha_ok(repo, text, head):
            out.append(f"review: the judge's commit in {rel} is not an ancestor of {head[:7]}")
    return out


def commit_problems(repo, state, head):
    out = []
    gate = state.get("gate") or {}
    if not gate.get("ok"):
        out.append("commit: no passing gate (run: item_gate.py record-gate <item>)")
    elif gate.get("sha") != head:
        out.append(
            "commit: gate was run on {}, HEAD is {}; run record-gate again".format(
                gate.get("sha"), head
            )
        )
    if head == head_sha(repo) and run_git(repo, "status", "--porcelain", "--untracked-files=no")[1]:
        out.append("commit: uncommitted changes to tracked files")
    return out


def pr_problems(repo, state, since):
    out = call_problems(repo, "pr", since, PR_CALLS)
    gh = env_override("ITEM_GATE_GH", "gh")
    branch = state.get("branch") or current_branch(repo)
    try:
        r = subprocess.run(
            [gh, "pr", "view", branch, "--json", "url"],
            cwd=str(repo),
            capture_output=True,
            text=True,
        )
        found = r.returncode == 0
    except OSError:
        found = False
    if not found:
        out.append(f"pr: no pull request found for branch {branch} (open it with gh pr create)")
    return out


def phase_problems(repo, item, phase, head=None, branch=None):
    state = load(repo, item)
    explicit_head = head
    head = head or head_sha(repo)
    since = state.get("started", {}).get(phase)
    if since is None:
        return [f"{phase}: not started (run: item_gate.py begin {item} {phase})"]
    if phase == "spec":
        return spec_problems(repo, item, state, since)
    if phase == "build":
        return build_problems(repo, item, state, since, explicit_head, branch)
    if phase == "verify":
        return verify_problems(repo, since, explicit_head)
    if phase == "review":
        return review_problems(repo, item, since, head)
    if phase == "commit":
        return commit_problems(repo, state, head)
    return pr_problems(repo, state, since)


def missing(repo, item, upto, head=None, branch=None):
    """Problems up to a phase; `head`/`branch` default to the checkout (pr_gate passes the PR's)."""
    out = []
    for phase in PHASES[: PHASES.index(upto) + 1]:
        out.extend(phase_problems(repo, item, phase, head, branch))
    return out


def active_item(repo: Path, branch: str) -> str | None:
    items = state_dir(repo) / "items"
    if not items.is_dir():
        return None
    for f in sorted(items.glob("*.json")):
        try:
            if json.loads(f.read_text()).get("branch") == branch:
                return f.stem
        except ValueError:
            continue
    return None


def fail(msg):
    print(msg, file=sys.stderr)
    return 1


def response_failed(resp):
    if isinstance(resp, dict):
        return bool(resp.get("is_error")) or bool(resp.get("error"))
    if isinstance(resp, str):
        return resp.startswith("Error") or "Unknown skill" in resp
    return False


def command_segments(command):
    """The simple commands in a shell line, as word lists. Heredoc bodies and redirects drop out."""
    kept, waiting = [], []
    lines = command.replace("\\\n", " ").split("\n")
    for number, line in enumerate(lines):
        if waiting:
            if line.strip() == waiting[0]:
                waiting.pop(0)
            continue
        later = [rest.strip() for rest in lines[number + 1 :]]
        # a `<<word` that never closes is not a heredoc (`$((1<<n))`, a quoted "<<EOF")
        waiting = [m.group(2) for m in HEREDOC.finditer(line) if m.group(2) in later]
        kept.append(line)
    lex = shlex.shlex("\n".join(kept), posix=True, punctuation_chars=PUNCTUATION)
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""  # shlex would swallow the newline after a comment
    segments, words, redirected = [], [], False
    for token in lex:
        if token and set(token) <= set(PUNCTUATION):
            if "<" in token or ">" in token:
                if words and words[-1].isdigit():
                    words.pop()
                redirected = True
                continue
            segments.append(words)
            words = []
        elif not redirected:
            words.append(token)
        redirected = False
    segments.append(words)
    return [words for words in map(unwrap, segments) if words]


def unwrap(words):
    """Drop `VAR=x`, wrappers such as `env` or `nice`, and the wrappers' own options."""
    wrapped = False
    while words:
        if words[0] in WRAPPERS or ASSIGNMENT.match(words[0]):
            wrapped = True
        elif not (wrapped and (words[0].startswith("-") or words[0].isdigit())):
            break
        words = words[1:]
    return words


def enter(cwd, target):
    """The directory after `cd target` or `-C target`; None when the gate can't know it."""
    target = os.path.expanduser(os.path.expandvars(target))
    if "$" in target or "`" in target or (cwd is None and not os.path.isabs(target)):
        return None
    path = os.path.join(cwd or "", target)
    return path if os.path.isdir(path) else None


def git_commits(segments, cwd, index_touched=False):
    """([(directory, commit args, index changed first)], index changed by the end)."""
    found = []
    for words in segments:
        program = os.path.basename(words[0])
        if program in SHELLS:
            for flag, script in zip(words[1:], words[2:]):  # noqa: B905 (3.9 has no strict=)
                if flag.startswith("-") and flag.endswith("c"):
                    inner, index_touched = git_commits(command_segments(script), cwd, index_touched)
                    found += inner
                    break
        elif program == "cd" and len(words) > 1:
            cwd = enter(cwd, words[1])
        elif program == "git":
            where, i = cwd, 1
            while i < len(words) and words[i].startswith("-"):
                if words[i] == "-C" and i + 1 < len(words):
                    where = enter(where, words[i + 1])
                i += 2 if words[i] in GIT_VALUE_OPTS else 1
            if i >= len(words):
                continue
            sub, args = words[i], words[i + 1 :]
            if sub != "commit" and where:
                alias = run_git(where, "config", "--get", "alias." + sub)[1].split()
                if alias[:1] == ["commit"]:
                    sub, args = "commit", alias[1:] + args
            if sub == "commit":
                found.append((where, args, index_touched))
            elif sub in INDEX_COMMANDS:
                index_touched = True
        else:  # `xargs git add`, `find -exec git add`
            pairs = zip(words, words[1:])  # noqa: B905 (3.9 has no strict=)
            if any(a == "git" and b in INDEX_COMMANDS for a, b in pairs):
                index_touched = True
    return found, index_touched


def commit_options(args):
    """(does `git commit` itself stage something, -m message texts, -F message files)."""
    stages, messages, files, i = False, [], [], 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return stages or i + 1 < len(args), messages, files
        if arg.startswith("--"):
            name, eq, value = arg.partition("=")
            stages = stages or name in STAGING_LONG
            if name in VALUE_LONG and not eq:
                i += 1
                value = args[i] if i < len(args) else ""
            if name == "--message":
                messages.append(value)
            elif name == "--file":
                files.append(value)
        elif arg.startswith("-") and len(arg) > 1:
            for j, letter in enumerate(arg[1:], 1):
                if letter in "aiop":
                    stages = True
                elif letter in "mFCct":
                    value = arg[j + 1 :]
                    if not value:
                        i += 1
                        value = args[i] if i < len(args) else ""
                    if letter == "m":
                        messages.append(value)
                    elif letter == "F":
                        files.append(value)
                    break
                elif letter in "Su":  # their optional value is attached
                    break
        else:
            stages = True  # a pathspec commits the working-tree copy
        i += 1
    return stages, messages, files


def gate_skip_reason(command, where, messages, files):
    texts = list(messages)
    for name in files:
        try:
            texts.append((Path(where or ".") / name).read_text())
        except (OSError, UnicodeDecodeError):
            pass
    if "<<" in command:  # a heredoc message: its lines are lines of the command
        texts.append(command)
    for text in texts:
        m = GATE_SKIP.search(text)
        if m:
            return m.group(1).strip()
    return None


def commit_readiness(repo):
    """(item, problems): no problems means code may be committed on this branch."""
    branch = current_branch(repo)
    item = active_item(repo, branch)
    if item is None:
        return None, [f"no item is tracked for branch {branch}"]
    problems = phase_problems(repo, item, "spec")
    if "build" not in load(repo, item).get("started", {}):
        problems.append("build: the build phase has not started")
    return item, problems


def commit_block(where, stages):
    """The deny message for one `git commit`, or None when it may run."""
    if where is None:
        return (
            "commit blocked by .agents/hooks/item_gate.py: it can't tell which directory this "
            "commit runs in. Fix: write the directory out (no variables or $(...))."
        )
    code, top = run_git(where, "rev-parse", "--show-toplevel")
    if code != 0:
        return None  # not a repository: git itself will refuse
    # read the staged paths before the item state, so a broken state never blocks a docs commit
    staged = run_git(top, "diff", "--cached", "--name-only", "--no-renames", "-z")[1]
    paths = [p for p in staged.split("\0") if p.startswith(COMMIT_PATHS)]
    if not (stages or paths):
        return None
    item, problems = commit_readiness(Path(top))
    if not problems:
        return None
    if stages:
        what = (
            "this command stages files and commits in one go, so the gate can't see what gets "
            "committed. Run `git add` in its own call, then a plain `git commit` (no -a, no paths)."
        )
    else:
        what = "it commits code or tests ({}).".format(", ".join(paths[:5]))
    script = "python3 .agents/hooks/item_gate.py"
    if item is None:
        fix = (
            f"Fix: `{script} start <item>`, then `{script} begin <item> spec`, and follow the "
            "run-item skill (.claude/skills/run-item/SKILL.md)."
        )
    else:
        fix = (
            f"Fix: finish item {item}'s spec phase (call each missing skill with the Skill tool), "
            f"then `{script} begin {item} build` (run-item skill)."
        )
    lines = ["commit blocked by .agents/hooks/item_gate.py: " + what]
    lines += ["- " + p for p in problems]
    return "\n".join(lines + [fix, "Docs-only and spec-only commits pass."])


def guard_commits(command, segments, cwd, mode):
    for where, args, index_touched in git_commits(segments, cwd)[0]:
        stages, messages, files = commit_options(args)
        message = commit_block(where, stages or index_touched)
        if message is None:
            continue
        reason = gate_skip_reason(command, where, messages, files)
        if reason is None:
            print(message, file=sys.stderr)
            return 2
        if mode in UNASKABLE_MODES:
            print(
                f"Gate-skip is Ricardo's, and permission mode {mode} can't ask him. "
                "Ricardo: run this commit in your own terminal.\n" + message,
                file=sys.stderr,
            )
            return 2
        decision = {
            "hookEventName": "PreToolUse",
            "permissionDecision": ask_or_deny(),
            "permissionDecisionReason": f"Gate-skip: {reason}\nApprove only if you asked for "
            "this skip.\n" + message,
        }
        print(json.dumps({"hookSpecificOutput": decision}))
        return 0
    return 0


def ask_or_deny():
    """Claude Code can ask the user; Codex has no "ask" and would let the call run."""
    return "ask" if os.environ.get("CLAUDE_PROJECT_DIR") else "deny"


def writes_state(tool_input):
    path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    return bool(path) and "/.claude/state/" in os.path.abspath(path)


def guard_shell(command, cwd, mode):
    try:
        segments = command_segments(command)
    except ValueError:  # unbalanced quotes: assume the worst if it looks like a commit
        if not re.search(r"\bgit\b[^\n;&|]*\bcommit\b(?!-)", command):
            return 0
        segments = [["git", "add"], ["git", "commit"]]
    # A command that names the gate, runs Python and has a bare `log` or `prompt` word
    # is refused, so `bash -c`, a copied script or `X=prompt` can't forge a hook call;
    # `pytest -k prompt`, grep and an item named `prompt-hook` still run. `approve` is
    # refused too: this guard only runs where the prompt hook records the approval.
    words = re.split(r"[\s;&|()<>'\"`$=]+", command)
    runs_python = any(re.fullmatch(r"(?:.*/)?python[0-9.]*", w) for w in words)
    hook_words = ("log", "prompt", "approve")
    pairs = zip(words, words[1:])  # noqa: B905 (3.9 has no strict=)
    called = next((b for a, b in pairs if a.endswith("item_gate.py") and b in hook_words), None)
    word = called or next((w for w in words if w in hook_words), None)
    if "item_gate" in command and word and (runs_python or called):
        hook = "PostToolUse" if word == "log" else "UserPromptSubmit"
        print(f"{STATE_WRITE_MSG}: only the {hook} hook runs `{word}`", file=sys.stderr)
        return 2
    return guard_commits(command, segments, cwd, mode)


def cmd_guard():
    try:
        data = json.load(sys.stdin)
        tool_input = data.get("tool_input") or {}
        cmd = tool_input.get("command") or ""
        if writes_state(tool_input) or (".claude/state" in cmd and not SOLE_INVOCATION.match(cmd)):
            print(STATE_WRITE_MSG, file=sys.stderr)
            return 2
        cwd = data.get("cwd") or os.getcwd()
        mode = data.get("permission_mode") or "default"
    except Exception:
        return 0  # unreadable payload: never lock every tool call
    # Codex's apply_patch sends the patch as `command`: file text, not a shell line.
    if data.get("tool_name") == "apply_patch" or ("git" not in cmd and "item_gate" not in cmd):
        return 0
    try:
        return guard_shell(cmd, cwd, mode)
    except Exception as e:  # a broken check must not let a commit through unseen
        print(f"commit blocked: item_gate.py could not check this command ({e!r})", file=sys.stderr)
        return 2


def nudge_board(repo, item, passed=()):
    """Record passed phases, then wake item_board.py in the background. Never waits, never fails."""
    try:
        if not item or not load(repo, item).get("board"):
            return
        folder = state_dir(repo) / "board"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / (item + ".jsonl")).open("a") as fh:
            for phase in passed:
                fh.write(json.dumps({"phase": phase, "ts": time.time()}) + "\n")
        script, null = Path(__file__).with_name("item_board.py"), subprocess.DEVNULL
        subprocess.Popen(
            [sys.executable, str(script), item],
            cwd=str(repo),
            stdin=null,
            stdout=null,
            stderr=null,
            start_new_session=True,
        )
    except Exception:
        pass


def cmd_log():
    try:
        data = json.load(sys.stdin)
        tool = data.get("tool_name")
        tin = data.get("tool_input") or {}
        if tool == "Skill":
            name = tin.get("skill")
        elif tool == "Agent":
            sub = tin.get("subagent_type")
            name = "agent:" + sub if sub else None
        else:
            name = None
        if not name or response_failed(data.get("tool_response")):
            return 0
        repo = repo_root(data.get("cwd") or None)
        d = state_dir(repo)
        d.mkdir(parents=True, exist_ok=True)
        with (d / "calls.jsonl").open("a") as fh:
            fh.write(json.dumps({"ts": time.time(), "name": str(name)}) + "\n")
        nudge_board(repo, active_item(repo, current_branch(repo)))
    except Exception:
        pass
    return 0


def approval_target(repo, text):
    """The item a message approves, or (None, why not); (None, None) when it is no approval."""
    m = APPROVAL.match(text.strip())
    if not m:
        return None, None
    named = (m.group(1) or "").lower()
    branch = current_branch(repo)
    if named and not item_path(repo, named).is_file():
        return None, f"No item {named} is tracked; nothing to approve."
    item = named or active_item(repo, branch)
    if item is None:
        return None, f"No item is tracked for branch {branch}; nothing to approve."
    if load(repo, item).get("branch") != branch:
        return (
            None,
            f"Item {item} belongs to branch {load(repo, item).get('branch')}, not {branch}.",
        )
    return item, None


def record_approval(repo, text):
    """(approved?, message) for a user message; message is None when it is no approval."""
    item, why = approval_target(repo, text)
    if not item:
        return False, why
    state = load(repo, item)
    if state.get("docs") != 2:
        return False, f"Item {item} has no page to approve."
    problems = page_problems(repo, item)
    if problems:
        return False, "Not approved yet:\n" + "\n".join("- " + p for p in problems)
    state["approval"] = {"sha256": page_hash(repo, item), "ts": time.time()}
    save(repo, item, state)
    return True, f"Approved by the user: {item}"


def cmd_prompt():
    """UserPromptSubmit: record the user's approval of the page. Never blocks the message."""
    try:
        data = json.load(sys.stdin)
        _, why = record_approval(repo_root(data.get("cwd") or None), data.get("prompt") or "")
        if why:
            print(why)
    except Exception:
        pass
    return 0


def cmd_approve(repo, item):
    """For agents with no prompt hook: run only right after the user typed `approved`."""
    ok, why = record_approval(repo, f"approve {item}")
    print(why)
    return 0 if ok else 1


def cmd_start(repo, item):
    branch = current_branch(repo)
    if branch in ("main", "HEAD"):
        return fail(f"start: refusing to track an item on {branch}; make a feature branch first")
    if item_path(repo, item).is_file():
        old = load(repo, item).get("branch")
        if old != branch:
            return fail(f"start: item {item} already tracks branch {old}, you are on {branch}")
        nudge_board(repo, item)
        print(f"OK: item {item} already started on {branch}")
        return 0
    save(
        repo,
        item,
        {"item": item, "branch": branch, "started": {}, "gate": {}, "board": True, "docs": 2},
    )
    nudge_board(repo, item)
    print(f"OK: item {item} started on {branch}")
    return 0


def cmd_begin(repo, item, phase):
    problems = missing(repo, item, PHASES[PHASES.index(phase) - 1]) if phase != PHASES[0] else []
    if problems:
        print("\n".join("- " + p for p in problems))
        return 1
    state = load(repo, item)
    state.setdefault("started", {}).setdefault(phase, time.time())
    save(repo, item, state)
    nudge_board(repo, item, PHASES[: PHASES.index(phase)])
    print(f"OK: {phase} started")
    return 0


def cmd_check(repo, item, phase):
    problems = phase_problems(repo, item, phase)
    if problems:
        print("\n".join("- " + p for p in problems))
        return 1
    nudge_board(repo, item, [phase])
    print(f"OK: {phase} done")
    return 0


def cmd_record_gate(repo, item):
    if run_git(repo, "status", "--porcelain", "--untracked-files=no")[1]:
        return fail("record-gate: uncommitted changes to tracked files; commit them first")
    raw = env_override("ITEM_GATE_CMDS")
    try:
        cmds = json.loads(raw) if raw else DEFAULT_GATE
        if not isinstance(cmds, list) or not all(
            isinstance(c, list) and c and all(isinstance(a, str) for a in c) for c in cmds
        ):
            raise ValueError("expected a list of argv lists")
    except ValueError as e:
        return fail(f"record-gate: bad ITEM_GATE_CMDS ({e})")
    all_ok = True
    for argv in cmds:
        try:
            code = subprocess.run(argv, cwd=str(repo)).returncode
        except OSError as e:
            return fail(f"record-gate: cannot run {argv[0]!r}: {e.strerror or e}")
        print(f"exit {code}: {' '.join(argv)}")
        all_ok = all_ok and code == 0
    state = load(repo, item)
    state["gate"] = {"sha": head_sha(repo), "ok": all_ok}
    save(repo, item, state)
    return 0 if all_ok else 1


def cmd_status(repo, item):
    state = load(repo, item)
    nudge_board(repo, item)
    for phase in PHASES:
        if phase not in state.get("started", {}):
            print(f"{phase}: not started")
            continue
        problems = phase_problems(repo, item, phase)
        print("{}: {}".format(phase, f"missing ({problems[0]})" if problems else "done"))
    return 0


USAGE = (
    "usage: item_gate.py log | guard | start <item> | begin <item> <phase> | check <item> <phase> "
    "| prompt | approve <item> | record-gate <item> | status <item>   (phases: {})".format(
        ", ".join(PHASES)
    )
)


def main(argv):
    if argv[:1] == ["log"]:
        return cmd_log()
    if argv[:1] == ["guard"]:
        return cmd_guard()
    if argv[:1] == ["prompt"]:
        return cmd_prompt()
    cmd, args = (argv[0] if argv else ""), argv[1:]
    needs_phase = cmd in ("begin", "check")
    if cmd not in ("start", "begin", "check", "record-gate", "status", "approve") or len(args) != (
        2 if needs_phase else 1
    ):
        return fail(USAGE)
    item = args[0]
    if not ITEM_RE.match(item):
        return fail(f"item name {item!r} must match {ITEM_RE.pattern}")
    if needs_phase and args[1] not in PHASES:
        return fail("unknown phase {!r} (phases: {})".format(args[1], ", ".join(PHASES)))
    repo = repo_root()
    if cmd != "start" and not item_path(repo, item).is_file():
        return fail(f"no item {item}: run item_gate.py start {item}")
    if cmd == "start":
        return cmd_start(repo, item)
    if cmd == "begin":
        return cmd_begin(repo, item, args[1])
    if cmd == "check":
        return cmd_check(repo, item, args[1])
    if cmd == "record-gate":
        return cmd_record_gate(repo, item)
    if cmd == "approve":
        return cmd_approve(repo, item)
    return cmd_status(repo, item)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
