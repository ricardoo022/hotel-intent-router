#!/usr/bin/env python3
"""Show an item's six phases on the Kanvas board of the main checkout: item_board.py <item>.

Started by item_gate.py in the background, or run by hand. It only reads the gate's records and
writes through kanvas.py, so running it twice, late or after a failure gives the same board.
Runs on the system python3 (3.9 on macOS): stdlib only.
"""

from __future__ import annotations

import calendar
import fcntl
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import item_gate as gate

KANVAS = Path(__file__).resolve().parents[2] / ".agents/skills/kanvas/kanvas.py"
ACTOR = "item-gate"
PREFIX_OK = re.compile(r"^[A-Z][A-Z0-9]{0,5}$")
WHAT = {  # phase -> (what the agent does, its output)
    "spec": (
        "Read the plan item, choose the design, and write the steps, the tests and the proof "
        "for each result.",
        "docs/design-docs/<item>.md and docs/product-specs/<item>.html",
    ),
    "build": (
        "Sonnet subagents write the code, one spec step at a time, with each test seen failing "
        "first.",
        "code and tests on the item's branch, every spec step ticked",
    ),
    "verify": (
        "Run the real thing the way a user would and check the numbers against an independent "
        "source.",
        "saved command output (capture.sh)",
    ),
    "review": (
        "Check the work again, then have two fresh agents look for problems, and fix what they "
        "confirm.",
        "docs/reviews/<item>.md with a verdict",
    ),
    "commit": (
        "Commit the work and run the linter and every test on that commit.",
        "a commit with all checks passing",
    ),
    "pr": (
        "Write the description, have a fresh reader check it, and open a draft pull request. "
        "Merging is yours.",
        "a draft pull request",
    ),
}
CALLS = {  # phase -> the gate's own lists
    "spec": gate.SPEC_CALLS,
    "build": gate.BUILD_CALLS,
    "verify": gate.VERIFY_CALLS,
    "review": gate.REVIEW_CALLS,
    "commit": [],
    "pr": gate.PR_CALLS,
}
EXTRA = {
    "build": ", and one of " + " or ".join(gate.BUILD_ANY),
    "verify": " (validate-data is added when data or results change)",
}


def board_file(repo):
    """(the board, "") or (None, why it is off). A write must never dirty an item's checkout."""
    code, common = gate.run_git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if code != 0 or Path(common).name != ".git":
        return None, "this repository has no main checkout"
    main = Path(common).parent
    board = main / "kanvas.json"
    if not board.is_file():
        return None, f"no kanvas.json in {main}"
    if gate.run_git(main, "ls-files", "--error-unmatch", "kanvas.json")[0] != 0:
        return board, ""  # untracked: no gate can see a change
    if Path(repo).resolve() == main.resolve():
        return None, "the item runs in the main checkout and kanvas.json is tracked there"
    if gate.run_git(main, "status", "--porcelain", "--", "kanvas.json")[1]:
        return board, ""  # already uncommitted: one more change adds no new dirt
    branch = gate.current_branch(main)
    if gate.active_item(main, branch):
        return None, f"the main checkout is on {branch}, which has its own item"
    return board, ""


PHASE_NAMES = {"pr": "PR"}


def label(item):
    return item.replace("-", " ").upper()


def title(item, phase):
    name = PHASE_NAMES.get(phase, phase.capitalize())
    return f"{label(item)}: {gate.PHASES.index(phase) + 1} {name}"


def load_board(board):
    return json.loads(board.read_text())


def cards(data, item):
    """phase -> card, found by its exact title and made by item-gate."""
    mine = {t["title"]: t for t in data["tasks"] if t.get("by") == ACTOR}
    return {p: mine[title(item, p)] for p in gate.PHASES if title(item, p) in mine}


def output(item, phase):
    return WHAT[phase][1].replace("<item>", item)


def describe(item, phase):
    calls = CALLS[phase]
    skills = ", ".join(c for c in calls if not c.startswith("agent:")) + EXTRA.get(phase, "")
    agents = ", ".join(c[6:] for c in calls if c.startswith("agent:"))
    return "\n".join(
        [
            WHAT[phase][0],
            f"Skills: {skills or 'none'}",
            f"Agents: {agents or 'none'}",
            f"Output: {output(item, phase)}",
        ]
    )


def phase_desc(item, data, phase):
    """A phase card's description. No dependency on the plan card: it would pull the PR card
    under the plan card's YOLO."""
    name = label(item)
    plan = [
        t["id"] for t in data["tasks"] if t["title"].startswith(name + ":") and t.get("by") != ACTOR
    ]
    return describe(item, phase) + (f"\nPlan card: {plan[0]}" if plan else "")


def proposals(item, data):
    """The batch for `kanvas.py batch`: one group, six cards, each after the one before."""
    name = label(item)
    prefix = re.sub(r"[^A-Z0-9]", "", name)
    taken = [g["id"] for g in data["groups"] if g["name"].lower() != name.lower()]
    group = {"name": name}
    if PREFIX_OK.match(prefix) and prefix not in taken:
        group["prefix"] = prefix
    tasks = []
    for phase in gate.PHASES:
        deps = [t["title"] for t in tasks[-1:]]
        desc = phase_desc(item, data, phase)
        tasks.append({"title": title(item, phase), "group": name, "desc": desc, "deps": deps})
    return {"groups": [group], "tasks": tasks}


TASK_RE = re.compile(r"^#{2,3} Task (\d+): (.*?)\s*$")
HEAD_RE = re.compile(r"^#{1,3}\s")
STEP_RE = re.compile(r"^\s*- \[([ xX])\] (.*?)\s*$")


def read_plan(text):
    """[(n, title, [(ticked, text)])] for each Task heading; (0, "", steps) if there is none."""
    tasks, loose, fenced = [], [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif fenced:
            continue
        elif m := TASK_RE.match(line):
            tasks.append((int(m[1]), m[2], []))
        elif HEAD_RE.match(line):
            tasks.append(None)
        elif m := STEP_RE.match(line):
            step = (m[1] != " ", m[2])
            loose.append(step)
            if tasks and tasks[-1]:
                tasks[-1][2].append(step)
    tasks = [t for t in tasks if t]
    return tasks or ([(0, "", loose)] if loose else [])


def plan_text(steps):
    done = sum(1 for ticked, _ in steps if ticked)
    lines = [f"- [{'x' if ticked else ' '}] {text}" for ticked, text in steps]
    return "\n".join([f"{done} of {len(steps)} steps ticked", "", *lines])


def task_cards(data, item):
    """task number -> the item-gate card whose title starts with `<LABEL>: 2.<n> `."""
    found, head = {}, f"{label(item)}: 2."
    for t in data["tasks"]:
        m = (
            t.get("by") == ACTOR
            and t["title"].startswith(head)
            and re.match(r"(\d+) ", t["title"][len(head) :])
        )
        if m:
            found[int(m[1])] = t
    return found


def noted(card, text):
    return any(n.get("by") == ACTOR and n.get("text") == text for n in card.get("notes") or [])


def link_build(board, item):
    """A proposed Build card waits for the last task card; repaired on every sync."""
    data = load_board(board)
    found, build = task_cards(data, item), cards(data, item)["build"]
    if found and build["state"] == "proposed":
        last = found[max(found)]["id"]
        if last.upper() not in [d.upper() for d in build.get("deps", [])]:
            kanvas(board, "depend", build["id"], last)


def sync_plan(repo, item, board, rows):
    """Once the spec passed: one proposed card per Task, kept up to date with the spec."""
    spec = gate.spec_file(repo, item)
    if not any(r.get("phase") == "spec" for r in rows) or not spec.is_file():
        return
    plan, data = read_plan(spec.read_text()), load_board(board)
    mine = cards(data, item)
    if "spec" not in mine or "build" not in mine:
        return
    build, have = mine["build"], task_cards(data, item)
    clicked = any(c["state"] != "proposed" or c.get("yolo") for c in mine.values())
    if plan and plan[0][0] == 0:  # no Task heading: the steps go on the Build card
        for card in have.values():
            if card["state"] == "proposed":
                kanvas(board, "withdraw", card["id"])
        text = plan_text(plan[0][2])
        if waiting(build):
            return
        if build["state"] == "proposed":
            desc = phase_desc(item, data, "build") + "\n\n" + text
            if build["desc"] != desc:
                kanvas(board, "edit", build["id"], "--desc", desc)
        elif not noted(build, note := "\n".join(["Plan:", *(f"- {t}" for _, t in plan[0][2])])):
            kanvas(board, "note", build["id"], note)
        return
    want = {n: (name, steps) for n, name, steps in plan}
    full = {n: f"{label(item)}: 2.{n} {name}" for n, (name, _) in want.items()}
    for n, card in have.items():
        if n not in want and card["state"] == "proposed":
            kanvas(board, "withdraw", card["id"])
    for n in sorted(want.keys() & have.keys()):
        (_, steps), card, name = want[n], have[n], full[n]
        if waiting(card):
            continue
        if card["state"] == "proposed":
            if (card["title"], card["desc"]) != (name, plan_text(steps)):
                kanvas(board, "edit", card["id"], "--title", name, "--desc", plan_text(steps))
            continue
        first = "Spec changed. Steps now:"
        said = [n_["text"] for n_ in card.get("notes") or [] if n_["text"].startswith(first)]
        shown = said[-1] if said else card.get("desc", "")
        old = [m[2] for m in map(STEP_RE.match, shown.splitlines()) if m] or [
            line[2:] for line in shown.splitlines() if line.startswith("- ")
        ]
        if old != [t for _, t in steps]:
            kanvas(board, "note", card["id"], "\n".join([first, *(f"- {t}" for _, t in steps)]))
    sent = {r["phase"] for r in rows}
    new = [n for n in sorted(want) if n not in have and f"task-{n}" not in sent]
    if not new:
        link_build(board, item)
        return
    if clicked:
        lines = [f"Task {n}: {want[n][0]} ({len(want[n][1])} steps)" for n in new]
        if not waiting(build) and not noted(build, text := "\n".join(["Plan:", *lines])):
            kanvas(board, "note", build["id"], text)
        return
    prev, tasks = mine["spec"]["id"], []
    for n in sorted(want):
        if n in new:
            desc = plan_text(want[n][1])
            tasks.append({"title": full[n], "group": label(item), "desc": desc, "deps": [prev]})
            prev = full[n]
        elif n in have:
            prev = have[n]["id"]
    kanvas(board, "batch", stdin=json.dumps({"tasks": tasks}))
    with (gate.state_dir(repo) / "board" / (item + ".jsonl")).open("a") as fh:
        fh.writelines(json.dumps({"phase": f"task-{n}", "ts": time.time()}) + "\n" for n in new)
    link_build(board, item)


def kanvas(board, *args, stdin=None):
    r = subprocess.run(
        [sys.executable, str(KANVAS), *args, "-b", str(board), "--as", ACTOR],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip())


def read_rows(path):
    rows = []
    for line in path.read_text().splitlines() if path.is_file() else []:
        try:
            row = json.loads(line)
            if isinstance(row, dict) and isinstance(row["ts"], (int, float)):
                rows.append(row)
        except (ValueError, KeyError):
            continue
    return rows


def waiting(card):
    """A person's open change request or question: a note of ours would count as the answer."""
    notes = card.get("notes") or []
    if card["state"] == "proposed":
        for note in reversed(notes):
            if note.get("by") != "human":
                return False
            if str(note.get("text", "")).startswith("Changes requested:"):
                return True
    last = notes[-1] if card["state"] == "doing" and notes else {}
    return last.get("by") != "human" and str(last.get("text", "")).startswith("Question:")


def sent_back(card):
    """When a person last sent the card back (0 if never)."""
    latest = 0
    for n in card.get("notes") or []:
        if n.get("by") == "human" and str(n.get("text", "")).startswith("Sent back:"):
            try:
                latest = max(latest, calendar.timegm(time.strptime(n["at"], "%Y-%m-%dT%H:%M:%SZ")))
            except (KeyError, ValueError, TypeError):
                pass
    return latest


def call_names(started, phase, rows):
    """Calls made from the start of this phase to the start of the next one that began."""
    later = [t for p, t in started.items() if gate.PHASES.index(p) > gate.PHASES.index(phase)]
    end = min(later, default=float("inf"))
    return [c["name"] for c in rows if started[phase] <= c["ts"] < end]


def look(board, item, phase):
    """The phase's card and every task by ID, from the board as it is now."""
    data = load_board(board)
    return cards(data, item).get(phase), {t["id"].upper(): t for t in data["tasks"]}


def shown(name):
    return name[6:] + " agent" if name.startswith("agent:") else name


def missing_notes(card, names):
    have = {n["text"] for n in card.get("notes", []) if n.get("by") == ACTOR}
    texts, seen = ["Phase started"], {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        said = "the " + shown(name) if name.startswith("agent:") else name
        texts.append(f"Called {said}" + (f" ({seen[name]})" if seen[name] > 1 else ""))
    return [t for t in texts if t not in have]


def summary(item, phase, names, steps=()):
    lines = [f"Passed the {phase} check.", "Output: " + output(item, phase)]
    if steps:
        lines.append(f"{sum(1 for ticked, _ in steps if ticked)} of {len(steps)} steps ticked.")
    counts = {n: names.count(n) for n in dict.fromkeys(names)}
    called = [shown(n) + (f" ({c})" if c > 1 else "") for n, c in counts.items()]
    return "\n".join(lines + (["Called: " + ", ".join(called)] if called else []))


def move_tasks(item, board, plan, started):
    """Start each task card whose turn it is and finish the ones whose boxes are all ticked."""
    want = {n: steps for n, _, steps in plan}
    for n in sorted(task_cards(load_board(board), item)):
        data = load_board(board)
        card, states = task_cards(data, item)[n], {t["id"].upper(): t for t in data["tasks"]}
        for _ in range(2):  # start, then finish in the same run
            card = {t["id"]: t for t in load_board(board)["tasks"]}[card["id"]]
            if card["state"] in ("done", "review") or waiting(card):
                break
            deps = [states.get(d.upper(), {}).get("state") for d in card.get("deps", [])]
            if card["state"] == "todo" and "build" in started and all(d == "done" for d in deps):
                kanvas(board, "start", card["id"])
            elif card["state"] == "doing" and n not in want:
                kanvas(board, "finish", card["id"], "-m", "Removed from the spec.")
            elif card["state"] == "doing" and all(t for t, _ in want[n]):
                text = f"All {len(want[n])} steps ticked." if want[n] else "No steps in the spec."
                kanvas(board, "finish", card["id"], "-m", text)
            elif card["state"] == "doing":
                count = f"{sum(1 for t, _ in want[n] if t)} of {len(want[n])} steps ticked"
                counts = [
                    x["text"]
                    for x in card.get("notes") or []
                    if x.get("by") == ACTOR and re.fullmatch(r"\d+ of \d+ steps ticked", x["text"])
                ]
                last = counts[-1] if counts else card.get("desc", "").split("\n")[0]
                if count != last:
                    kanvas(board, "note", card["id"], count)


def replay(repo, item, board, passed):
    """Bring every started phase's card up to date; each decision reads the board again."""
    started = {p: t for p, t in gate.load(repo, item).get("started", {}).items() if p in WHAT}
    calls = gate.calls(repo)
    spec = gate.spec_file(repo, item)
    plan = read_plan(spec.read_text()) if spec.is_file() else None
    for phase in gate.PHASES:
        if phase == "build" and plan is not None:
            move_tasks(item, board, plan, started)
        card, _ = look(board, item, phase)
        if phase not in started or card is None or card["state"] in ("done", "review"):
            continue
        names = call_names(started, phase, calls)
        if not waiting(card):
            for text in missing_notes(card, names):
                kanvas(board, "note", card["id"], text)
        card, tasks = look(board, item, phase)
        deps = [tasks.get(d.upper(), {}).get("state") for d in card.get("deps", [])]
        if card["state"] == "todo" and all(d == "done" for d in deps):
            kanvas(board, "start", card["id"])
        card, _ = look(board, item, phase)
        if card["state"] == "doing" and not waiting(card):
            if passed.get(phase, 0) > sent_back(card):
                steps = [s for _, _, st in plan or [] for s in st] if phase == "build" else []
                if task_cards(load_board(board), item):
                    steps = []
                kanvas(board, "finish", card["id"], "-m", summary(item, phase, names, steps))


def sync(repo, item):
    board, why = board_file(repo)
    if board is None:
        return f"board off: {why}"
    record = gate.state_dir(repo) / "board" / (item + ".jsonl")
    rows = read_rows(record)
    if not any(r.get("phase") == "proposed" for r in rows):
        data = load_board(board)
        if not cards(data, item):  # cards a person removed are not proposed again
            kanvas(board, "batch", stdin=json.dumps(proposals(item, data)))
        with record.open("a") as fh:
            fh.write(json.dumps({"phase": "proposed", "ts": time.time()}) + "\n")
    passed = {}
    for r in rows:
        passed[r["phase"]] = max(passed.get(r["phase"], 0), r["ts"])
    sync_plan(repo, item, board, rows)
    replay(repo, item, board, passed)
    mine = cards(load_board(board), item)
    line = f"{board}: " + ", ".join(f"{c['id']} {c['state']}" for c in mine.values())
    if mine.get("pr", {}).get("state") == "proposed":
        extra = task_cards(load_board(board), item)
        what = f"the six phases and the {len(extra)} task cards" if extra else "all six"
        line += f". Turn on YOLO on {mine['pr']['id']} to approve {what}."
    return line


def main(argv):
    if len(argv) != 1 or not gate.ITEM_RE.match(argv[0]):
        return gate.fail("usage: item_board.py <item>")
    repo, item = gate.repo_root(), argv[0]
    if not gate.item_path(repo, item).is_file():
        return gate.fail(f"no item {item}: run item_gate.py start {item}")
    folder = gate.state_dir(repo) / "board"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (item + ".lock")).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            line, code = sync(repo, item), 0
        except Exception as e:  # the next event tries again
            line, code = f"error: {e}", 1
    (folder / (item + ".log")).write_text(line + "\n")
    print(line)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
