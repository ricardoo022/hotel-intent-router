#!/usr/bin/env python3
"""PreToolUse(Bash) gate for `gh pr create` and `gh pr edit --body*` in this repo.

Every PR, docs-only too: the description must pass check_description.py (verify-hotel-router
skill): the five-part layout, no test results as Evidence, and the length limit. A body the
gate can't read is blocked. A `Length-exception: <reason>` line waives the length limit only,
and only if the user says yes: the gate returns `ask`, or blocks in modes that can't ask.

When the PR changes scripts/ or src/hotel_router/, block (exit 2) unless:
  1. `### Evidence` cites a file written by verify-hotel-router's capture.sh
     (.../hotel-router-verify/<RUN_ID>/evidence/<step>.{cmd,out,err,exit}) whose step exited 0,
     printed something, and ran after the last code commit;
  2. a docs/reviews/*.md file changed in this PR has a verdict (Accept / Revise) and a line
     `Judge reviewed commit: <sha>`, where <sha> is the head or an ancestor of it with only
     docs/reviews/ changed since.
A call that sets a body must be one `gh pr` command with nothing run before it.
Such a call can't hold $(...) or backticks either.
Not covered: `gh api`, gh aliases, scripts or other wrappers (xargs, eval) that call gh,
edits made on GitHub. It guards against mistakes, not against someone set on evading it.
Docs-only PRs need only the description rules. ~/.agents/hooks/pr-proof.py separately
checks the Verification headings and the Acceptance table.
If the diff can't be computed (no main ref), the gate blocks; any other internal error lets
the command through, so a bug here never locks the repo.
Runs on the system python3 (3.9 on macOS): stdlib only, no 3.10+ syntax.
"""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

CODE_PATHS = ("scripts/", "src/hotel_router/")
ITEM_PATHS = CODE_PATHS + (
    "docs/superpowers/specs/",
    "docs/design-docs/",
    "docs/product-specs/",
    "docs/reviews/",
)
REVIEWS = "docs/reviews/"
# Like pr-proof.py, plus `env`, `command`, `VAR=x` and similar prefixes before `gh`.
PREFIX = r"(?:(?:env|command|exec|nohup|time)\s+(?:-\S+\s+)*|[A-Za-z_]\w*=\S*\s+)*"
RUN = r"(?:^|[;&|(\n]|\b(?:ba|z)?sh\s+-c\s+[\"'])\s*" + PREFIX + r"gh\s+pr\s+"
STOP = r"\s`'\"()<>\[\]|"
CAPTURE = re.compile(
    rf"[^{STOP}]*hotel-router-verify/[^{STOP}]+/evidence/[^{STOP}/]+\.(?:cmd|out|err|exit)\b"
)
JUDGE_LINE = re.compile(r"judge reviewed commit:\s*`?([0-9a-f]{7,40})\b", re.I)
VERDICT = re.compile(r"\b(?:Accept|Revise)\b")

CAPTURE_FIX = (
    "`### Evidence` cites no capture file that exists on disk. Run the verify-hotel-router "
    "skill (.claude/skills/verify-hotel-router/SKILL.md): "
    '.claude/skills/verify-hotel-router/scripts/capture.sh "$EVID" <step> -- uv run python '
    "scripts/NN_*.py ..., then paste the absolute path of $EVID/<step>.out and its measured "
    "numbers under ### Evidence. A test count is not Evidence."
)
CAPTURE_BAD = (
    "every capture cited in `### Evidence` exited non-zero, printed nothing, or is older than "
    "the last commit touching scripts/ or src/hotel_router/. Rerun capture.sh on the head "
    "commit with a new step name and cite that .out file."
)
JUDGE_FIX = (
    "no judge review covers the head commit. Launch the ml-judge agent (fresh context) on the "
    "diff, write its verdicts (Accept / Accept with caveats / Revise) to docs/reviews/<item>.md "
    "with the line `Judge reviewed commit: <sha of the reviewed commit>`, and commit it. Code "
    "commits made after the review need a new review."
)


NO_ITEM = (
    "this PR changes scripts/, src/hotel_router/, a spec, a design, a product page or "
    "docs/reviews/ but "
    "no item is tracked for branch `{}`. Run `python3 .agents/hooks/item_gate.py start <item>` "
    "and follow the run-item skill (.claude/skills/run-item/SKILL.md)."
)
CODE_HEADER = (
    "PR blocked by the repo gate (.agents/hooks/pr_gate.py): this PR changes scripts/ "
    "or src/hotel_router/, so it needs proof from a real run and an independent judge."
)
ITEM_HEADER = "PR blocked by the repo gate: the item workflow (run-item skill) is incomplete."


DESCRIPTION_HEADER = (
    "PR blocked by the repo gate: the PR description breaks a fixed rule (run-item, "
    "'PR description layout'). Save it to a file, run "
    ".claude/skills/verify-hotel-router/scripts/check_description.py <file> until it passes, "
    "then use --body-file <file>."
)
UNREADABLE = (
    "the gate can't read this PR body. Write it to a file and pass --body-file <file> "
    "(not --fill, --web, standard input or a shell substitution)."
)
NO_SUBSTITUTION = (
    "a call that sets the PR body can't contain $(...) or backticks: they run before gh reads "
    "the body. Type the values, or run that command first in its own call"
)
LENGTH_EXCEPTION = re.compile(r"^Length-exception:[ \t]*(\S.*?)[ \t]*$", re.M)


def ask_or_deny():
    """Claude Code can ask the user; Codex has no "ask" and would let the call run."""
    return "ask" if os.environ.get("CLAUDE_PROJECT_DIR") else "deny"


CANT_ASK = ("bypassPermissions", "dontAsk")
CHECK_DIR = Path(".claude/skills/verify-hotel-router/scripts")


def load_check():
    """The same rules the skill runs. None (with a warning) if this checkout has no copy."""
    folder = Path(__file__).resolve().parents[2] / CHECK_DIR
    if not (folder / "check_description.py").is_file():
        print("pr_gate.py: description check skipped, script not found", file=sys.stderr)
        return None
    sys.path.insert(0, str(folder))
    import check_description

    return check_description


SEPARATORS = set(";&|()\n")
KEYWORDS = (
    "env",
    "command",
    "exec",
    "nohup",
    "time",
    "timeout",
    "then",
    "do",
    "else",
    "if",
    "!",
    "{",
)
ONE_COMMAND = "set the PR body with one `gh pr` command per call"
ALONE = (
    "run the `gh pr` command on its own: nothing may run before it in the same call, because "
    "it could change the body file or the folder after the gate reads it"
)


SUBSTITUTION = "__substitution__"
HEREDOC_START = re.compile(r"<<-?[ \t]*(\\?)(['\"]?)([A-Za-z_]\w*)\2")


def scan(cmd, i=0, closer=None):
    """Read shell text the way quoting works.

    Returns (text, substitutions, end). `text` has no comments and no heredoc bodies, and each
    command substitution that would run is replaced by one placeholder word, so it stays part
    of its command. `substitutions` holds the commands inside them. Single-quoted text is
    copied as it is. Raises ValueError if a quote or substitution is left open.
    """
    out, subs, pending, quote, depth = [], [], [], "", 0
    while i < len(cmd):
        c = cmd[i]
        if quote == "'":
            quote = "" if c == "'" else quote
        elif c == "\\":
            if cmd[i + 1 : i + 2] != "\n":
                out.append(cmd[i : i + 2])
            i += 2
            continue
        elif c == closer and not quote and depth == 0:
            return "".join(out), subs, i + 1
        elif cmd.startswith("$(", i) or (c == "`" and closer != "`"):
            width, end = (2, ")") if c == "$" else (1, "`")
            inner, nested, after = scan(cmd, i + width, end)
            if after is None:
                raise ValueError("open substitution")
            subs += [inner, *nested]
            out.append(SUBSTITUTION)
            i = after
            continue
        elif quote == '"':
            quote = "" if c == '"' else quote
        elif c in "'\"":
            quote = c
        elif c == "#" and (i == 0 or cmd[i - 1] in " \t\n;&|("):
            while i < len(cmd) and cmd[i] != "\n":
                i += 1
            continue
        elif cmd.startswith("<<<", i):
            out.append("<<<")
            i += 3
            continue
        elif m := HEREDOC_START.match(cmd, i):
            pending.append((m.group(3), not (m.group(1) or m.group(2))))
            i = m.end()
            continue
        elif c == "\n" and pending:
            out.append("\n")
            i += 1
            for delimiter, expands in pending:
                stop = re.compile(rf"^[ \t]*{delimiter}[ \t]*$", re.M).search(cmd, i)
                body = cmd[i : stop.start() if stop else len(cmd)]
                if expands:  # an unquoted heredoc runs the substitutions in its body
                    subs += substitutions_in(body)
                i = stop.end() if stop else len(cmd)
            pending = []
            continue
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        out.append(c)
        i += 1
    if quote:
        raise ValueError("open quote")
    return "".join(out), subs, None


def substitutions_in(body):
    found = []
    for m in re.finditer(r"(?<!\\)(\$\(|`)", body):
        inner, nested, after = scan(body, m.end(), ")" if m.group(1) == "$(" else "`")
        if after is not None:
            found += [inner, *nested]
    return found


def segments(text):
    """Scanned text split into simple commands. Quoted text stays one word."""
    lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    out = [[]]
    for tok in lex:
        if tok and set(tok) <= SEPARATORS:
            out.append([])
        else:
            out[-1].append(tok)
    return [s for s in out if s]


def skip_repo_flag(words, i):
    while i < len(words) and words[i].startswith(("-R", "--repo")):
        i += 2 if words[i] in ("-R", "--repo") else 1
    return i


def pr_call(words):
    """(verb, arguments) if this simple command is `gh pr create|new|edit`, else None."""
    i = 0
    while i < len(words) and (
        words[i] in KEYWORDS
        or words[i].startswith("-")
        or re.match(r"[A-Za-z_]\w*=|\d+[smhd]?$", words[i])  # VAR=x, `timeout 60`
    ):
        i += 1
    if i >= len(words) or os.path.basename(words[i]) != "gh":
        return None
    i = skip_repo_flag(words, i + 1)
    if i >= len(words) or words[i] != "pr":
        return None
    i = skip_repo_flag(words, i + 1)
    if i >= len(words) or words[i] not in ("create", "new", "edit"):
        return None
    return ("edit" if words[i] == "edit" else "create"), words[i + 1 :]


def pr_calls(cmd):
    """(every `gh pr` call as (runs first, verb, arguments), does the command substitute?)."""
    text, subs, _ = scan(cmd)
    out = []
    for n, words in enumerate(segments(text)):
        call = pr_call(words)
        if call:
            out.append((n == 0, *call))
            continue
        for i, word in enumerate(words):
            shell_text = (
                i >= 2
                and re.fullmatch(r"-\w*c", words[i - 1])
                and os.path.basename(words[i - 2]) in ("sh", "bash", "zsh")
            )
            if shell_text:
                inside, _ = pr_calls(word)
                out += [(first and n == 0, v, a) for first, v, a in inside]
    for inner in subs:  # already flat: scan() returns nested substitutions too
        for words in segments(scan(inner)[0]):
            call = pr_call(words)
            if call:
                out.append((False, *call))
    return out, bool(subs)


def body_flags(args):
    """[(is a file, value)] for every spelling gh accepts: --body=x, -bx, -F=x, -dF x."""
    found = []
    for i, arg in enumerate(args):
        following = args[i + 1] if i + 1 < len(args) else ""
        long = re.fullmatch(r"--(body|body-file)(?:=(.*))?", arg, re.S)
        short = re.fullmatch(r"-[dfwe]*([bF])(.*)", arg, re.S)
        if long:
            value = following if long.group(2) is None else long.group(2)
            found.append((long.group(1) == "body-file", value))
        elif short:
            rest = short.group(2)
            value = following if not rest else rest[1:] if rest.startswith("=") else rest
            found.append((short.group(1) == "F", value))
    return found


def description_text(flags, cwd):
    """The body gh would send, or None if the gate can't know it."""
    if len(flags) != 1:
        return None
    is_file, value = flags[0]
    if not is_file:
        return None if "$(" in value or value.startswith("$") else value
    value = os.path.expandvars(value.replace("${PWD}", str(cwd)).replace("$PWD", str(cwd)))
    if "$" in value or "`" in value or value == "-":
        return None
    try:
        return Path(cwd, os.path.expanduser(value)).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def description_check(text, mode):
    """Returns (problems that block, question for the user or None)."""
    check = load_check()
    if check is None:
        return [], None
    if text is None:
        return [UNREADABLE], None
    body = check.clean(text)
    layout, length = check.layout_problems(body), check.length_problems(body)
    reason = LENGTH_EXCEPTION.search(check.without_code_blocks(body))
    if layout or not (length and reason):
        return layout + length, None
    if mode in CANT_ASK:
        return length + [f"a length exception needs your yes, and mode {mode} can't ask"], None
    return [], (
        f"This PR description is over the limit ({'; '.join(length)}). "
        f"Reason given: {reason.group(1)}. Allow this exception for this PR?"
    )


def load_item_gate():
    """Imported lazily so a broken item_gate.py makes this hook skip (fail open), not crash."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import item_gate

    return item_gate


class GateError(Exception):
    """The gate can't tell what the PR changes; block rather than guess."""


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def ok(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True).returncode == 0


def resolve(repo, ref):
    for cand in (ref, "origin/" + ref):
        if ok(repo, "rev-parse", "-q", "--verify", cand + "^{commit}"):
            return git(repo, "rev-parse", cand + "^{commit}")
    raise GateError(f"can't find the PR head `{ref}` locally: push or fetch it, then retry")


def merge_base(repo, head):
    """Fork point from main, using whichever of main / origin/main is further ahead."""
    refs = [r for r in ("origin/main", "main") if ok(repo, "rev-parse", "-q", "--verify", r)]
    if not refs:
        raise GateError("no `main` or `origin/main` ref to diff against: run `git fetch origin`")
    bases = [git(repo, "merge-base", r, head) for r in refs]
    return min(bases, key=lambda b: int(git(repo, "rev-list", "--count", f"{b}..{head}")))


def evidence_section(body):
    m = re.search(r"^###\s+Evidence\s*$", body, re.M | re.I)
    if not m:
        return ""
    rest = body[m.end() :]
    nxt = re.search(r"^#{2,3}\s", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def capture_problem(body, repo, code_time):
    cited = []
    for text in CAPTURE.findall(evidence_section(body)):
        path = repo / os.path.expanduser(os.path.expandvars(text))  # absolute ignores repo
        if path.is_file():
            cited.append(path)
    if not cited:
        return CAPTURE_FIX
    for path in cited:
        out, code = path.with_suffix(".out"), path.with_suffix(".exit")
        if not (out.is_file() and code.is_file()):
            continue
        if (
            code.read_text().strip() == "0"
            and out.stat().st_size > 0
            and code.stat().st_mtime >= code_time
        ):
            return None
    return CAPTURE_BAD


def judge_covers(repo, head, changed):
    for name in (c for c in changed if c.startswith(REVIEWS) and c.endswith(".md")):
        if not ok(repo, "cat-file", "-e", f"{head}:{name}"):
            continue  # deleted in this PR
        text = git(repo, "show", f"{head}:{name}")
        if not VERDICT.search(text):
            continue
        for sha in JUDGE_LINE.findall(text):
            if not ok(repo, "merge-base", "--is-ancestor", sha, head):
                continue
            since = git(repo, "diff", "--name-only", "--no-renames", sha, head).split("\n")
            if all(p.startswith(REVIEWS) for p in since if p):
                return True
    return False


def problems(body, repo, head_ref="HEAD"):
    """Returns (code problems, item-workflow problems)."""
    head = resolve(repo, head_ref)
    base = merge_base(repo, head)
    diff = git(repo, "diff", "--name-only", "--no-renames", "-z", base, head)
    changed = [p for p in diff.split("\0") if p]
    out = []
    if any(p.startswith(CODE_PATHS) for p in changed):
        code_time = int(
            git(repo, "log", "-1", "--format=%ct", f"{base}..{head}", "--", *CODE_PATHS)
        )
        reason = capture_problem(body, repo, code_time)
        if reason:
            out.append(reason)
        if not judge_covers(repo, head, changed):
            out.append(JUDGE_FIX)
    branch = git(repo, "rev-parse", "--abbrev-ref", head_ref)
    item_gate = load_item_gate()
    item = item_gate.active_item(repo, branch)
    item_out = []
    if item:  # a tracked item must have finished every phase up to commit, code or not
        item_out.extend(item_gate.missing(repo, item, "commit", head=head, branch=branch))
    elif any(p.startswith(ITEM_PATHS) for p in changed):
        item_out.append(NO_ITEM.format(branch))
    return out, item_out


def head_flag(toks):
    for i, flag in enumerate(toks[:-1]):
        if flag in ("--head", "-H"):
            return toks[i + 1].split(":")[-1]  # owner:branch -> branch
    return "HEAD"


def block(groups):
    blocks = [h + "\n- " + "\n- ".join(i) for h, i in groups if i]
    if blocks:
        print("\n\n".join(blocks), file=sys.stderr)
    return 2 if blocks else 0


def main():
    data = json.load(sys.stdin)
    cmd = data.get("tool_input", {}).get("command", "")
    try:
        calls, substitutes = pr_calls(cmd)
    except ValueError:  # unbalanced quotes: can't tell what runs
        if re.search(RUN + r"(create|new|edit)\b", cmd):
            return block([(DESCRIPTION_HEADER, [UNREADABLE])])
        return 0
    # An edit that leaves the body alone is not checked; --help changes nothing.
    calls = [
        (first, verb, args, body_flags(args))
        for first, verb, args in calls
        if not {"--help", "-h"} & set(args)
    ]
    calls = [c for c in calls if c[1] == "create" or c[3]]
    if not calls:
        return 0
    first, _, args, flags = calls[0]
    cwd = data.get("cwd") or os.getcwd()
    text = description_text(flags, cwd)
    if len(calls) > 1:
        desc_issues, question = [ONE_COMMAND], None
    else:
        desc_issues, question = description_check(text, data.get("permission_mode"))
        if not first:
            desc_issues, question = [ALONE, *desc_issues], None
        elif substitutes:
            desc_issues, question = [NO_SUBSTITUTION, *desc_issues], None
    try:
        repo = Path(git(cwd, "rev-parse", "--show-toplevel"))
        body = cmd + "\n" + (text or "")
        code_issues, item_issues = problems(body, repo, head_flag(args))
    except GateError as e:
        code_issues, item_issues = [str(e)], []
    except Exception:
        if not desc_issues:
            raise  # a bug elsewhere in the gate never locks the repo
        code_issues, item_issues = [], []
    groups = [
        (DESCRIPTION_HEADER, desc_issues),
        (CODE_HEADER, code_issues),
        (ITEM_HEADER, item_issues),
    ]
    if block(groups):
        return 2
    if question:
        decision = {
            "hookEventName": "PreToolUse",
            "permissionDecision": ask_or_deny(),
            "permissionDecisionReason": question,
        }
        print(json.dumps({"hookSpecificOutput": decision}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # never lock the repo on a bug in the gate itself
        print(f"pr_gate.py: skipped, internal error: {e!r}", file=sys.stderr)
        sys.exit(0)
