#!/usr/bin/env python3
"""Generate the Codex copy (.agents/, .codex/) from the Claude one (.claude/). Stdlib only.

Without --check, writes the copy. With --check, writes nothing and exits 1 on any drift.
Edit only .claude/ (skills, agents, settings): the only differences in the copy are the ones
made here. Hooks are not copied: they live in .agents/hooks/, shared by every agent.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

# Skills in .agents/skills/ installed by other tools: not generated from .claude/.
NOT_GENERATED = ("kanvas", "huggingface-best", "huggingface-trackio")
# `~/.claude/...` is the user's own folder, and .claude/state/ is shared by both agents: kept.
PATHS = (
    (r"(?<!~/)\.claude/skills\b(?!/\*)", ".agents/skills"),  # `skills/*` names Claude's folder
    (r"(?<!~/)\.claude/agents/([\w-]+)\.md\b", r".codex/agents/\1.toml"),
    (r"(?<!~/)\.claude/agents\b", ".codex/agents"),
)


def repath(text: str) -> str:
    for pattern, new in PATHS:
        text = re.sub(pattern, new, text)
    return text


def listed(root: Path, *paths: str) -> list[str]:
    """Tracked and new files; ignored ones (caches, installed skills) are left out."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard", "--", *paths],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted({p for p in out.split("\0") if p and (root / p).is_file()})


def agent_toml(text: str) -> str:
    """Claude's agent .md as Codex's .toml. `tools` and `model` are Claude-only: dropped."""
    _, front, body = text.split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in front.splitlines() if ": " in line)
    body = body.strip().replace("\\", "\\\\").replace('"""', '""\\"')
    head = "".join(
        f"{key} = {json.dumps(meta[key], ensure_ascii=False)}\n" for key in ("name", "description")
    )
    return f'{head}developer_instructions = """\n{body}"""\n'


def codex_hooks(settings: str) -> str:
    """.codex/hooks.json from the hooks in .claude/settings.json.

    Codex runs a hook in the session's folder and has no $CLAUDE_PROJECT_DIR; its docs say to
    resolve repo-local hooks from the git root. The commands already name .agents/hooks/.
    """
    hooks = json.loads(settings)["hooks"]
    for groups in hooks.values():
        for group in groups:
            for hook in group["hooks"]:
                command = hook["command"].replace(
                    "$CLAUDE_PROJECT_DIR", "$(git rev-parse --show-toplevel)"
                )
                hook["command"] = repath(command)
    return json.dumps({"hooks": hooks}, indent=2) + "\n"


def expected(root: Path) -> dict[str, tuple[bytes, int]]:
    """Every generated file: path -> (content, source mode)."""
    out = {}
    settings = root / ".claude/settings.json"
    out[".codex/hooks.json"] = (codex_hooks(settings.read_text()).encode(), 0o644)
    for name in listed(root, ".claude/skills", ".claude/agents"):
        source = root / name
        _, kind, rest = name.split("/", 2)
        if kind == "skills" and rest.split("/")[0] in NOT_GENERATED:
            continue
        text = source.read_bytes().decode()
        if kind == "agents":
            target = f".codex/agents/{source.stem}.toml"
            text = agent_toml(repath(text))
        else:
            target = f".agents/skills/{rest}"
            text = repath(text)
        out[target] = (text.encode(), source.stat().st_mode & 0o777)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report drift, write nothing")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    root = args.root
    files = expected(root)
    problems = []
    for name, (content, mode) in files.items():
        path = root / name
        executable = bool(mode & 0o100)
        if (
            path.is_file()
            and path.read_bytes() == content
            and bool(path.stat().st_mode & 0o100) == executable
        ):
            continue
        if args.check:
            problems.append(f"differs: {name}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        path.chmod(0o755 if executable else 0o644)
        print(f"wrote {name}")
    for name in listed(root, ".agents/skills", ".codex/hooks", ".codex/agents"):
        parts = name.split("/")
        if name not in files and not (parts[1] == "skills" and parts[2] in NOT_GENERATED):
            problems.append(f"no source: {name} (delete it, or add it under .claude/)")
    if problems:
        print("\n".join(problems))
        print("Codex copy is out of date. Fix: python3 .github/scripts/sync_agents.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
