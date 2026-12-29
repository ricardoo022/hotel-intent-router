"""item_board.py shows an item's six phases on the Kanvas board in the main checkout.

Every test runs the real item_gate.py, item_board.py and kanvas.py in a throwaway git repo:
a main checkout on `main` with a tracked kanvas.json, and a linked worktree on branch `feat`.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOKS = REPO_ROOT / ".agents" / "hooks"
SYSTEM_PYTHON = shutil.which("python3", path=os.defpath)
ITEM = "m5-b1"
EMPTY_BOARD = {"kanvas": 1, "title": "t", "groups": [], "tasks": []}

sys.path.insert(0, str(HOOKS))
import item_board  # noqa: E402
import item_gate  # noqa: E402


def git(cwd, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def script(cwd, name, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("KANVAS_BOARD", "KANVAS_AGENT")}
    return subprocess.run(
        [SYSTEM_PYTHON, str(HOOKS / name), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=env,
    )


def track(where, item, started=None):
    """The item state `start` writes (with the board flag), without running the gate."""
    branch = git(where, "rev-parse", "--abbrev-ref", "HEAD")
    state = {"item": item, "branch": branch, "started": started or {}, "gate": {}, "board": True}
    item_gate.save(where, item, state)


def make_world(
    tmp_path, in_main=False, busy=False, untrack=False, dirty=False, plan=False, tracked=True
):
    """(checkout where the item runs, the main checkout's kanvas.json)."""
    main = tmp_path / "main"
    main.mkdir(parents=True)
    git(main, "init", "-q", "-b", "main")
    board = dict(EMPTY_BOARD, tasks=[])
    if plan:
        board["tasks"] = [
            {"id": "G-01", "title": "M5 B1: package it", "state": "review", "by": "claude"}
        ]
    (main / "kanvas.json").write_text(json.dumps(board, indent=2) + "\n")
    git(main, "add", ".")
    git(main, "commit", "-qm", "base")
    where = main
    if not in_main:
        where = tmp_path / "wt"
        git(main, "worktree", "add", "-q", "-b", "feat", str(where))
    else:
        git(main, "checkout", "-qb", "feat")
    if tracked:
        track(where, ITEM)
    if busy:
        git(main, "checkout", "-qb", "other")
        track(main, "other-item")
    if untrack:
        git(main, "rm", "-q", "--cached", "kanvas.json")
        git(main, "commit", "-qm", "untrack")
    if dirty:
        (main / "kanvas.json").write_text(json.dumps(dict(board, title="edited")) + "\n")
    return where, main / "kanvas.json"


def sync(where):
    return script(where, "item_board.py", ITEM)


def cards(board_file):
    tasks = json.loads(board_file.read_text())["tasks"]
    return [t for t in tasks if t.get("by") == "item-gate"]


def test_start_shows_six_linked_phases_with_their_skills(tmp_path):
    where, board_file = make_world(tmp_path)
    own_copy = (where / "kanvas.json").read_bytes()
    result = sync(where)
    assert result.returncode == 0, result.stderr
    got = cards(board_file)
    assert [t["id"] for t in got] == [f"M5B1-0{n}" for n in range(1, 7)]
    assert all(t["state"] == "proposed" for t in got)
    assert [t.get("deps", []) for t in got] == [[]] + [[got[i]["id"]] for i in range(5)]
    wanted = [
        item_gate.SPEC_CALLS,
        item_gate.BUILD_CALLS + item_gate.BUILD_ANY,
        item_gate.VERIFY_CALLS,
        item_gate.REVIEW_CALLS,
        [],
        item_gate.PR_CALLS,
    ]
    for card, names in zip(got, wanted):  # noqa: B905
        assert all(n.replace("agent:", "") in card["desc"] for n in names), card["title"]
    assert got[2]["title"] == "M5 B1: 3 Verify"
    assert got[5]["title"] == "M5 B1: 6 PR"
    assert "Turn on YOLO on M5B1-06" in result.stdout
    assert (where / "kanvas.json").read_bytes() == own_copy


def test_repeated_sync_changes_nothing(tmp_path):
    where, board_file = make_world(tmp_path)
    sync(where)
    before = board_file.read_bytes()
    (item_gate.state_dir(where) / "board" / f"{ITEM}.jsonl").unlink()  # a lost record
    assert sync(where).returncode == 0
    assert board_file.read_bytes() == before


def test_cards_a_person_removed_do_not_come_back(tmp_path):
    where, board_file = make_world(tmp_path)
    sync(where)
    board = json.loads(board_file.read_text())
    for kept in (3, 0):
        board["tasks"] = board["tasks"][:kept]
        board_file.write_text(json.dumps(board))
        sync(where)
        assert len(cards(board_file)) == kept


def test_plan_card_is_named_and_untouched(tmp_path):
    where, board_file = make_world(tmp_path, plan=True)
    before = json.loads(board_file.read_text())["tasks"][0]
    sync(where)
    tasks = json.loads(board_file.read_text())["tasks"]
    assert tasks[0] == before
    assert all(t["desc"].endswith("Plan card: G-01") for t in cards(board_file))


@pytest.mark.parametrize(
    "options, writes",
    [
        ({"in_main": True}, False),
        ({"in_main": True, "dirty": True}, False),
        ({"in_main": True, "untrack": True}, True),
        ({"busy": True}, False),
        ({"busy": True, "untrack": True}, True),
        ({"busy": True, "dirty": True}, True),
    ],
)
def test_board_off_when_a_write_would_dirty_an_items_checkout(tmp_path, options, writes):
    where, board_file = make_world(tmp_path, **options)
    before = board_file.read_bytes()
    result = sync(where)
    assert result.returncode == 0, result.stderr
    assert (len(cards(board_file)) == 6) is writes
    assert ("board off" in result.stdout) is not writes
    if not writes:
        assert board_file.read_bytes() == before


def test_item_without_a_state_file_is_an_error_and_leaves_no_folder(tmp_path):
    where, _ = make_world(tmp_path)
    result = script(where, "item_board.py", "no-such-item")
    assert result.returncode == 1
    assert "no-such-item" in result.stderr
    assert not (where / ".claude" / "state" / "board").exists()


BASE = time.time() - 100  # phases start at BASE + 10 * n, calls and passes fall inside them


def play(where, started=0, passed=0, calls=()):
    """Write what the gate would: phases begun, phases passed, and (phase number, name) calls."""
    stamps = {p: BASE + 10 * n for n, p in enumerate(item_gate.PHASES[:started], 1)}
    track(where, ITEM, stamps)
    state = item_gate.state_dir(where)
    (state / "board").mkdir(parents=True, exist_ok=True)
    rows = [
        {"phase": p, "ts": BASE + 10 * n + 5} for n, p in enumerate(item_gate.PHASES[:passed], 1)
    ]
    with (state / "board" / f"{ITEM}.jsonl").open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    with (state / "calls.jsonl").open("a") as fh:
        for n, name in calls:
            fh.write(json.dumps({"ts": BASE + 10 * n + 1, "name": name}) + "\n")


def edit_board(board_file, change):
    board = json.loads(board_file.read_text())
    change(board)
    board_file.write_text(json.dumps(board, indent=2) + "\n")


def click_yolo(board_file):
    """What the browser's yoloOn does: YOLO on the PR card, its proposed chain approved."""

    def change(board):
        for card in board["tasks"]:
            card["state"] = "todo" if card["state"] == "proposed" else card["state"]
        next(t for t in board["tasks"] if t["title"].endswith(": 6 PR"))["yolo"] = True

    edit_board(board_file, change)


def notes(board_file, n):
    return [x["text"] for x in cards(board_file)[n - 1].get("notes", [])]


def states(board_file):
    return [c["state"] for c in cards(board_file)]


def test_notes_show_before_approval_and_catch_up_after_the_click(tmp_path):
    where, board_file = make_world(tmp_path)
    play(where, started=2, passed=1, calls=[(1, "writing-specs"), (2, "pstack:tdd")])
    result = sync(where)
    assert states(board_file) == ["proposed"] * 6
    assert notes(board_file, 1) == ["Phase started", "Called writing-specs"]
    assert "Turn on YOLO on M5B1-06" in result.stdout
    click_yolo(board_file)
    result = sync(where)
    assert states(board_file) == ["done", "doing", "todo", "todo", "todo", "todo"]
    assert "Turn on YOLO" not in result.stdout


def test_whole_item_ends_with_pr_in_review(tmp_path):
    where, board_file = make_world(tmp_path)
    play(where, started=6, passed=6, calls=[(1, "writing-specs"), (4, "agent:ml-judge")])
    sync(where)
    click_yolo(board_file)
    assert sync(where).returncode == 0
    assert states(board_file) == ["done"] * 5 + ["review"]
    assert notes(board_file, 1)[-1] == (
        "Passed the spec check.\nOutput: docs/design-docs/m5-b1.md and "
        "docs/product-specs/m5-b1.html\nCalled: writing-specs"
    )
    assert notes(board_file, 4)[-2:] == ["Called the ml-judge agent", notes(board_file, 4)[-1]]
    assert notes(board_file, 4)[-1].endswith("Called: ml-judge agent")
    assert notes(board_file, 6)[-1].startswith("Passed the pr check.")


def test_repeated_calls_are_counted_once_each(tmp_path):
    where, board_file = make_world(tmp_path)
    play(where, started=1, calls=[(1, "writing-specs"), (1, "writing-specs")])
    sync(where)
    assert notes(board_file, 1)[1:] == ["Called writing-specs", "Called writing-specs (2)"]
    before = board_file.read_bytes()
    sync(where)
    assert board_file.read_bytes() == before


def test_no_note_answers_a_persons_request(tmp_path):
    where, board_file = make_world(tmp_path)
    play(where)
    sync(where)
    play(where, started=1, calls=[(1, "writing-specs")])
    ask = {"at": "2026-01-01T00:00:00Z", "by": "human", "text": "Changes requested: shorter"}
    edit_board(board_file, lambda b: b["tasks"][-6].setdefault("notes", []).append(ask))
    sync(where)
    assert notes(board_file, 1) == [ask["text"]]
    answer = {"at": "2026-01-01T00:01:00Z", "by": "claude", "text": "Shortened."}
    edit_board(board_file, lambda b: b["tasks"][-6].setdefault("notes", []).append(answer))
    sync(where)
    assert notes(board_file, 1)[-2:] == ["Phase started", "Called writing-specs"]


def test_sent_back_card_needs_a_new_pass(tmp_path):
    where, board_file = make_world(tmp_path)
    play(where, started=1, passed=1)
    sync(where)
    back = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(BASE + 50)), "by": "human"}
    back["text"] = "Sent back: redo"

    def send_back(board):
        board["tasks"][-6]["state"] = "doing"
        board["tasks"][-6].setdefault("notes", []).append(back)

    edit_board(board_file, send_back)
    sync(where)
    assert states(board_file)[0] == "doing"
    with (item_gate.state_dir(where) / "board" / f"{ITEM}.jsonl").open("a") as fh:
        fh.write(json.dumps({"phase": "spec", "ts": BASE + 90}) + "\n")
    sync(where)
    assert states(board_file)[0] == "review"


def test_a_phase_waits_for_the_one_before_it(tmp_path):
    where, board_file = make_world(tmp_path)
    play(where, started=2)
    sync(where)
    click_yolo(board_file)
    assert sync(where).returncode == 0
    assert states(board_file)[:2] == ["doing", "todo"]
    play(where, started=2, passed=1)  # spec passes
    sync(where)
    assert states(board_file)[:2] == ["done", "doing"]


def wait_for(check, seconds=10):
    end = time.time() + seconds
    while time.time() < end and not check():
        time.sleep(0.1)
    return check()


def test_the_real_product_page_passes_the_page_check():
    assert item_gate.page_problems(REPO_ROOT, "stage1-spec") == []


def test_gate_events_reach_the_board(tmp_path):
    where, board_file = make_world(tmp_path, tracked=False)
    record = item_gate.state_dir(where) / "board" / f"{ITEM}.jsonl"
    phases = lambda: [json.loads(x)["phase"] for x in record.read_text().splitlines()]  # noqa: E731
    gate = lambda *a: script(where, "item_gate.py", *a)  # noqa: E731
    assert gate("start", ITEM).returncode == 0
    assert wait_for(lambda: len(cards(board_file)) == 6)
    assert gate("begin", ITEM, "spec").returncode == 0
    assert wait_for(lambda: notes(board_file, 1) == ["Phase started"])
    call = {"tool_name": "Skill", "tool_input": {"skill": "writing-specs"}, "cwd": str(where)}
    subprocess.run(
        [SYSTEM_PYTHON, str(HOOKS / "item_gate.py"), "log"],
        input=json.dumps(call),
        text=True,
        cwd=where,
    )
    assert wait_for(lambda: notes(board_file, 1) == ["Phase started", "Called writing-specs"])
    names = item_gate.SPEC_CALLS
    with (item_gate.state_dir(where) / "calls.jsonl").open("a") as fh:
        fh.writelines(json.dumps({"ts": time.time(), "name": n}) + "\n" for n in names)
    spec = where / "docs" / "design-docs" / f"{ITEM}.md"
    spec.parent.mkdir(parents=True)
    spec.write_text("- [ ] step\n")
    shot = where / "docs" / "product-specs" / f"{ITEM}.html"
    shot.parent.mkdir(parents=True)
    shot.write_text((REPO_ROOT / "docs" / "product-specs" / "stage1-spec.html").read_text())
    say = {"prompt": "approve", "cwd": str(where)}
    subprocess.run(
        [SYSTEM_PYTHON, str(HOOKS / "item_gate.py"), "prompt"],
        input=json.dumps(say),
        text=True,
        cwd=where,
    )
    assert gate("check", ITEM, "spec").returncode == 0
    assert phases() == ["proposed", "spec"]
    assert gate("begin", ITEM, "build").returncode == 0
    assert wait_for(lambda: notes(board_file, 2) == ["Phase started"])
    assert phases() == ["proposed", "spec", "spec"]


def run_gate(where, hook=HOOKS / "item_gate.py"):
    out = []
    for args in (["start"], ["begin", "spec"], ["check", "spec"], ["status"]):
        began = time.time()
        r = subprocess.run(
            [SYSTEM_PYTHON, str(hook), args[0], ITEM, *args[1:]],
            cwd=where,
            capture_output=True,
            text=True,
        )
        assert time.time() - began < 2
        out.append((r.returncode, r.stdout, r.stderr))
    return out


def break_board(kind, main):
    board = main / "kanvas.json"
    if kind == "missing":
        board.unlink()
    elif kind == "invalid":
        board.write_text("{not json")
    elif kind == "locked":
        lock = main / "kanvas.json.lock"
        lock.write_text("")
        os.utime(lock, (time.time() + 600, time.time() + 600))


@pytest.mark.parametrize("kind", ["missing", "invalid", "locked", "read-only", "no board script"])
def test_gate_result_is_the_same_without_a_working_board(tmp_path, kind):
    good, _ = make_world(tmp_path / "good", tracked=False)
    bad, board_file = make_world(tmp_path / "bad", tracked=False)
    main = board_file.parent
    for w in (good, bad):
        write_spec(w, *THREE[:2])
    hook = HOOKS / "item_gate.py"
    if kind == "no board script":
        (tmp_path / "alone").mkdir()
        hook = shutil.copy(hook, tmp_path / "alone" / "item_gate.py")
    elif kind == "read-only":
        main.chmod(0o555)
    else:
        break_board(kind, main)
    try:
        assert run_gate(bad, hook) == run_gate(good)
    finally:
        main.chmod(0o755)


def test_items_started_before_the_board_are_left_alone(tmp_path):
    where, board_file = make_world(tmp_path, tracked=False)
    item_gate.save(where, ITEM, {"item": ITEM, "branch": "feat", "started": {}, "gate": {}})
    before = board_file.read_bytes()
    assert run_gate(where)[1][0] == 0
    time.sleep(1)
    assert board_file.read_bytes() == before
    assert not (where / ".claude" / "state" / "board").exists()


SPEC_WITH_TASKS = """# Spec
- [ ] outside any task

## Task 1: first
- [x] one  
  - [ ] two
### Task 2: second
- [X] three
```
## Task 9: fake
- [ ] fenced
```
## Notes
- [ ] after the tasks
"""


def test_read_plan_finds_tasks_and_their_steps():
    assert item_board.read_plan(SPEC_WITH_TASKS) == [
        (1, "first", [(True, "one"), (False, "two")]),
        (2, "second", [(True, "three")]),
    ]


def test_read_plan_without_tasks_lists_every_step():
    text = "# Spec\n- [ ] a\n```\n- [ ] no\n```\n- [x] b\n"
    assert item_board.read_plan(text) == [(0, "", [(False, "a"), (True, "b")])]
    assert item_board.read_plan("no steps here") == []


def test_plan_text_counts_ticks():
    steps = [(True, "a"), (False, "b"), (True, "c")]
    assert item_board.plan_text(steps) == "2 of 3 steps ticked\n\n- [x] a\n- [ ] b\n- [x] c"


def spec_text(*tasks, extra=""):
    """A spec: tasks are (title, [(ticked, step)]) pairs."""
    out = ["# Spec", extra]
    for n, (name, steps) in enumerate(tasks, 1):
        out.append(f"### Task {n}: {name}")
        out += [f"- [{'x' if t else ' '}] {s}" for t, s in steps]
    return "\n".join(out) + "\n"


THREE = [
    ("Load", [(False, "a1"), (False, "a2")]),
    ("Run", [(False, "b1")]),
    ("Save", [(False, "c1"), (False, "c2"), (False, "c3")]),
]


def write_spec(where, *tasks, **kw):
    path = item_gate.spec_file(where, ITEM)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec_text(*tasks, **kw))


def task_cards_of(board_file):
    return [c for c in cards(board_file) if ": 2." in c["title"]]


def build_card(board_file):
    return next(c for c in cards(board_file) if c["title"].endswith(": 2 Build"))


def rows(where):
    path = item_gate.state_dir(where) / "board" / f"{ITEM}.jsonl"
    return [json.loads(x)["phase"] for x in path.read_text().splitlines()]


def test_spec_pass_proposes_one_card_per_task(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    assert sync(where).returncode == 0
    spec = next(c for c in cards(board_file) if c["title"].endswith(": 1 Spec"))
    got = task_cards_of(board_file)
    assert [c["title"] for c in got] == [f"M5 B1: 2.{n} {t[0]}" for n, t in enumerate(THREE, 1)]
    assert all(c["state"] == "proposed" for c in got)
    assert [c["deps"] for c in got] == [[spec["id"]], [got[0]["id"]], [got[1]["id"]]]
    assert build_card(board_file)["deps"][1:] == [got[2]["id"]]
    assert got[2]["desc"] == "0 of 3 steps ticked\n\n- [ ] c1\n- [ ] c2\n- [ ] c3"
    assert "approve the six phases and the 3 task cards." in sync(where).stdout


def test_no_task_cards_before_the_spec_passes(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1)
    assert sync(where).returncode == 0
    assert task_cards_of(board_file) == []


def test_one_click_approves_everything(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    click_yolo(board_file)
    assert sync(where).returncode == 0
    assert len(task_cards_of(board_file)) == 3
    assert all(c["state"] != "proposed" for c in cards(board_file))


def test_after_the_click_the_plan_is_one_note_on_build(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    sync(where)
    click_yolo(board_file)
    play(where, started=1, passed=1)
    sync(where)
    assert task_cards_of(board_file) == []
    plan = [
        n["text"] for n in build_card(board_file).get("notes", []) if n["text"].startswith("Plan:")
    ]
    assert plan == ["Plan:\nTask 1: Load (2 steps)\nTask 2: Run (1 steps)\nTask 3: Save (3 steps)"]
    before = board_file.read_bytes()
    sync(where)
    assert board_file.read_bytes() == before


def test_spec_without_tasks_puts_the_steps_on_build(tmp_path):
    where, board_file = make_world(tmp_path)
    item_gate.spec_file(where, ITEM).parent.mkdir(parents=True)
    item_gate.spec_file(where, ITEM).write_text("# Spec\n- [x] one\n- [ ] two\n")
    play(where, started=1, passed=1)
    sync(where)
    assert task_cards_of(board_file) == []
    assert build_card(board_file)["desc"].endswith(
        "\n\n1 of 2 steps ticked\n\n- [x] one\n- [ ] two"
    )
    click_yolo(board_file)
    sync(where)
    sync(where)
    assert [
        n["text"] for n in build_card(board_file)["notes"] if n["text"].startswith("Plan:")
    ] == ["Plan:\n- one\n- two"]


def test_ticks_update_a_proposal_without_notes(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    ticked = [("Load", [(True, "a1"), (True, "a2")]), *THREE[1:]]
    write_spec(where, *ticked)
    sync(where)
    got = task_cards_of(board_file)
    assert got[0]["desc"].startswith("2 of 2 steps ticked")
    assert all(not c.get("notes") for c in got)


def test_changed_spec_updates_the_cards(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    ids = [c["id"] for c in task_cards_of(board_file)]
    path = item_gate.spec_file(where, ITEM)
    # task 1 renamed, task 3 removed, task 4 added
    path.write_text(
        "### Task 1: Load more\n- [ ] a1\n- [ ] a2\n"
        "### Task 2: Run\n- [ ] b1\n### Task 4: Extra\n- [ ] d1\n"
    )
    sync(where)
    live = {c["id"]: c for c in task_cards_of(board_file)}
    assert live[ids[0]]["title"] == "M5 B1: 2.1 Load more"
    assert not [c for c in live.values() if c["title"].startswith("M5 B1: 2.3")]
    new = next(c for c in live.values() if c["title"] == "M5 B1: 2.4 Extra")
    assert new["deps"] == [ids[1]]
    assert build_card(board_file)["deps"][1:] == [new["id"]]
    click_yolo(board_file)
    changed = "### Task 1: Load more\n- [ ] a1\n- [ ] changed\n"
    rest = "### Task 2: Run\n- [ ] b1\n### Task 4: Extra\n- [ ] d1\n"
    path.write_text(changed + rest)
    sync(where)
    sync(where)

    def said():
        first = next(c for c in cards(board_file) if c["id"] == ids[0])
        return [n["text"] for n in first.get("notes", []) if n["text"].startswith("Spec changed.")]

    assert said() == ["Spec changed. Steps now:\n- a1\n- changed"]
    path.write_text(changed.replace("[ ] a1", "[x] a1") + rest)
    sync(where)
    assert len(said()) == 1


def test_removed_task_cards_are_not_proposed_again(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    assert rows(where).count("task-2") == 1
    middle = task_cards_of(board_file)[1]["id"]
    edit_board(board_file, lambda b: b.update(tasks=[t for t in b["tasks"] if t["id"] != middle]))
    sync(where)
    assert [c["title"][7:10] for c in task_cards_of(board_file)] == ["2.1", "2.3"]


def tick(where, *tasks):
    write_spec(where, *tasks)


def all_ticked(tasks):
    return [(name, [(True, s) for _, s in steps]) for name, steps in tasks]


def task_states(board_file):
    return [c["state"] for c in task_cards_of(board_file)]


def test_task_cards_finish_when_every_box_is_ticked(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    click_yolo(board_file)
    play(where, started=2, passed=0)
    sync(where)
    assert task_states(board_file) == ["doing", "todo", "todo"]
    tick(where, ("Load", [(True, "a1"), (True, "a2")]), *THREE[1:])
    sync(where)
    assert task_states(board_file) == ["done", "doing", "todo"]
    assert task_cards_of(board_file)[0]["notes"][-1]["text"] == "All 2 steps ticked."
    tick(where, *all_ticked(THREE))
    sync(where)
    assert task_states(board_file) == ["done"] * 3
    assert build_card(board_file)["state"] == "doing"
    play(where, started=2, passed=2)
    sync(where)
    assert build_card(board_file)["state"] == "done"


def test_approved_card_shows_progress_once_per_sync(tmp_path):
    where, board_file = make_world(tmp_path)
    three = [("Load", [(False, "a1"), (False, "a2"), (False, "a3")]), *THREE[1:]]
    write_spec(where, *three)
    play(where, started=1, passed=1)
    sync(where)
    click_yolo(board_file)
    play(where, started=2, passed=0)
    sync(where)
    tick(where, ("Load", [(True, "a1"), (True, "a2"), (False, "a3")]), *three[1:])
    sync(where)
    sync(where)
    texts = [n["text"] for n in task_cards_of(board_file)[0]["notes"]]
    assert texts.count("2 of 3 steps ticked") == 1
    tick(where, ("Load", [(True, "a1"), (True, "a2"), (True, "a3")]), *three[1:])
    sync(where)
    texts = [n["text"] for n in task_cards_of(board_file)[0]["notes"]]
    assert "3 of 3 steps ticked" not in texts
    assert texts[-1] == "All 3 steps ticked."


def test_no_count_note_when_the_description_already_shows_it(tmp_path):
    where, board_file = make_world(tmp_path)
    three = [("Load", [(False, "a1"), (False, "a2"), (False, "a3")]), *THREE[1:]]
    write_spec(where, *three)
    play(where, started=1, passed=1)
    sync(where)
    tick(where, ("Load", [(True, "a1"), (True, "a2"), (False, "a3")]), *three[1:])
    sync(where)
    click_yolo(board_file)
    play(where, started=2, passed=0)
    sync(where)
    card = task_cards_of(board_file)[0]
    assert card["desc"].startswith("2 of 3 steps ticked")
    assert not [n for n in card.get("notes", []) if n["text"].endswith("steps ticked")]


def test_removed_approved_task_does_not_block_build(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    click_yolo(board_file)
    play(where, started=2, passed=0)
    sync(where)
    write_spec(where, *all_ticked(THREE[:1]), THREE[1])
    sync(where)
    assert task_states(board_file) == ["done", "doing", "todo"]
    write_spec(where, *all_ticked(THREE[:1]))
    sync(where)
    got = task_cards_of(board_file)
    assert [c["state"] for c in got] == ["done"] * 3
    assert got[1]["notes"][-1]["text"] == "Removed from the spec."
    assert build_card(board_file)["state"] == "doing"


def test_no_move_on_a_card_waiting_for_a_person(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    click_yolo(board_file)
    play(where, started=2, passed=0)
    sync(where)
    first = task_cards_of(board_file)[0]["id"]

    def ask(board):
        card = next(t for t in board["tasks"] if t["id"] == first)
        card.setdefault("notes", []).append({"by": "claude", "text": "Question: why?", "at": "x"})

    edit_board(board_file, ask)
    tick(where, *all_ticked(THREE))
    sync(where)
    assert task_states(board_file) == ["doing", "todo", "todo"]


def test_build_summary_counts_steps_without_tasks(tmp_path):
    where, board_file = make_world(tmp_path)
    item_gate.spec_file(where, ITEM).parent.mkdir(parents=True)
    item_gate.spec_file(where, ITEM).write_text("# Spec\n- [x] one\n- [ ] two\n- [x] three\n")
    play(where, started=2, passed=2)
    sync(where)
    click_yolo(board_file)
    sync(where)
    assert notes(board_file, 2)[-1].splitlines()[2] == "2 of 3 steps ticked."


def test_task_without_steps_does_not_block_build(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, THREE[0], ("Empty", []))
    play(where, started=1, passed=1)
    sync(where)
    click_yolo(board_file)
    play(where, started=2, passed=0)
    sync(where)
    write_spec(where, *all_ticked(THREE[:1]), ("Empty", []))
    sync(where)
    got = task_cards_of(board_file)
    assert [c["state"] for c in got] == ["done", "done"]
    assert got[1]["notes"][-1]["text"] == "No steps in the spec."
    assert build_card(board_file)["state"] == "doing"


def test_build_link_is_repaired_on_the_next_sync(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    last = task_cards_of(board_file)[-1]["id"]
    assert last in build_card(board_file)["deps"]

    def cut(board):
        for t in board["tasks"]:
            if t["title"].endswith(": 2 Build"):
                t["deps"] = [d for d in t["deps"] if d.upper() != last.upper()]

    edit_board(board_file, cut)
    assert last not in build_card(board_file)["deps"]
    sync(where)
    assert last in build_card(board_file)["deps"]


def test_spec_that_loses_its_tasks_withdraws_their_proposals(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    assert len(task_cards_of(board_file)) == 3
    item_gate.spec_file(where, ITEM).write_text("# Spec\n- [ ] only\n")
    sync(where)
    assert task_cards_of(board_file) == []


def test_read_plan_ignores_indented_fences():
    text = "## Task 1: a\n- [ ] x\n  ```\n  ## Task 9: no\n  - [ ] no\n  ```\n- [x] y\n"
    assert item_board.read_plan(text) == [(1, "a", [(False, "x"), (True, "y")])]


def test_task_cards_wait_for_the_build_phase(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *THREE)
    play(where, started=1, passed=1)
    sync(where)
    click_yolo(board_file)
    play(where, started=1, passed=1)
    sync(where)
    assert task_states(board_file) == ["todo"] * 3


def test_build_summary_has_no_step_line_with_task_cards(tmp_path):
    where, board_file = make_world(tmp_path)
    write_spec(where, *all_ticked(THREE))
    play(where, started=1, passed=1)
    sync(where)
    click_yolo(board_file)
    play(where, started=2, passed=0)
    sync(where)
    play(where, started=2, passed=2)
    sync(where)
    done = build_card(board_file)["notes"][-1]["text"]
    assert "steps ticked." not in done
    assert build_card(board_file)["state"] == "done"
