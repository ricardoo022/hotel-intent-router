"""M7 E1: answers file, paid loop, count and command; real data and client, no fakes."""

import csv
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.llm_backup import (
    COLUMNS,
    RESERVE_USD,
    Refused,
    check_answers,
    count_answers,
    finished,
    load_answers,
    message_id,
    run,
)
from hotel_router.router_actions import load_prompt
from hotel_router.router_clients import OpenRouterLlm, _m3
from hotel_router.synthetic import load_synthetic

ROOT = Path(__file__).resolve().parent.parent
MESSAGES = load_synthetic(ROOT / "data/processed/synthetic_val.csv")
M3_ANSWERS = ROOT / "results/llm_predictions_val.csv"
REAL_ANSWERS = ROOT / "results/m7_llm_backup_val.csv"
MODEL_ANSWERS = ROOT / "results/distilbert_varied_predictions_val_scaled.csv"
SCRIPT = ROOT / "scripts/22_llm_backup_val.py"
PROMPT_SHA = hashlib.sha256(load_prompt().encode()).hexdigest()
MODEL = _m3().MODEL
PROXY_URL = "http://127.0.0.1:1"
NO_FLAG_ID = "test_without_a_flag_prints_the_plan_and_calls_nothing"
NO_KEY_ID = "test_paid_without_a_key_makes_no_call"


def go(frame, path, max_tries=330, client_tries=1, **kw):
    kw = {"prompt_sha256": PROMPT_SHA, "model": MODEL, "max_usd": 0.50} | kw
    proxy = urllib.request.ProxyHandler({"https": PROXY_URL})  # nothing listens
    opener = urllib.request.build_opener(proxy).open
    llm = OpenRouterLlm("not-a-key", max_tries=client_tries, opener=opener)
    return run(frame, llm, path, max_tries=max_tries, **kw)


def has_text(path):
    """True when a cell equals a validation text, or holds one of 10+ characters
    (a one-word text can sit inside a label).
    """
    with path.open(newline="", encoding="utf-8") as handle:
        cells = [cell for row in csv.reader(handle) for cell in row]
    return any(
        cell == text or (len(text) >= 10 and text in cell)
        for cell in cells
        for text in MESSAGES["text"]
    )


@pytest.fixture
def path(tmp_path):
    return tmp_path / "answers.csv"


def test_ids_join_the_saved_model_answers():
    ids = [message_id(t) for t in MESSAGES["text"]]
    saved = pd.read_csv(MODEL_ANSWERS, dtype=str, keep_default_na=False)
    assert len(ids) == len(set(ids)) == 280 and ids == [message_id(t) for t in saved["text"]]


def test_failed_call_is_saved_without_text_and_stops_the_run(path, capsys):
    frame = MESSAGES.head(3)
    reason = go(frame, path)
    rows = load_answers(path)
    assert tuple(rows.columns) == COLUMNS and len(rows) == 1
    assert rows.loc[0, "id"] == message_id(frame["text"].iloc[0])
    assert rows.loc[0, "gold"] == frame["intent"].iloc[0] and rows.loc[0, "status"] == "failed"
    assert int(rows.loc[0, "tries"]) == int(rows.loc[0, "tries_without_cost"]) == 1
    assert pd.read_csv(path, dtype=str, keep_default_na=False).loc[0, "cost_usd"] == ""
    assert "URLError" in reason  # the failure is named
    printed = capsys.readouterr().out
    assert not has_text(path) and not any(len(t) >= 10 and t in printed for t in frame["text"])


def test_resume_asks_the_open_row_again_and_adds_to_it(path):
    frame = MESSAGES.head(1)
    go(frame, path, client_tries=2)
    first = load_answers(path).loc[0]
    go(frame, path, client_tries=2)
    second = load_answers(path)
    assert len(second) == 1 and int(first["tries"]) == 2
    assert int(second.loc[0, "tries"]) == int(second.loc[0, "tries_without_cost"]) == 4
    assert float(first["seconds"]) >= 2 and float(second.loc[0, "seconds"]) >= 4  # 2 s wait/try


def test_spending_cap_counts_tries_without_a_cost(path):
    cap = 2 * RESERVE_USD  # two tries, whatever they reported
    go(MESSAGES.head(1), path, max_usd=cap)
    go(MESSAGES.head(1), path, max_usd=cap)
    assert int(load_answers(path).loc[0, "tries"]) == 2
    before = path.read_bytes()
    assert "spending cap" in go(MESSAGES.head(1), path, max_usd=cap).lower()
    assert path.read_bytes() == before


def test_tries_limit_counts_retries_and_earlier_runs(path):
    frame = MESSAGES.head(1)
    go(frame, path, max_tries=1, client_tries=3)
    rows = load_answers(path)
    assert rows.loc[0, "status"] == "limit" and int(rows.loc[0, "tries"]) == 1
    before = path.read_bytes()
    assert "tries limit" in go(frame, path, max_tries=1, client_tries=3).lower()
    assert path.read_bytes() == before


def test_refuses_rows_that_do_not_fit(path, tmp_path):
    frame = MESSAGES.head(3)
    go(frame, path)  # one open row
    before = path.read_bytes()
    m3_sha = hashlib.sha256(_m3().PROMPT.encode()).hexdigest()
    for msgs, change in [
        (frame, {"prompt_sha256": m3_sha}),  # the real M3 prompt
        (frame, {"model": "openai/gpt-5"}),
        (frame.iloc[::-1], {}),
        (frame.assign(intent="changed gold"), {}),
    ]:
        with pytest.raises(Refused):
            go(msgs, path, **change)
        assert path.read_bytes() == before
    copy = tmp_path / "m3.csv"
    copy.write_bytes(M3_ANSWERS.read_bytes())
    with pytest.raises(Refused):
        load_answers(copy)


def test_refuses_a_finished_file_and_an_open_row_before_the_last(tmp_path):
    if not REAL_ANSWERS.exists():
        pytest.skip("not tested yet: needs the paid run")
    done = tmp_path / "done.csv"
    done.write_bytes(REAL_ANSWERS.read_bytes())
    with pytest.raises(Refused, match="already finished"):
        go(MESSAGES, done)
    assert done.read_bytes() == REAL_ANSWERS.read_bytes()
    early = load_answers(REAL_ANSWERS).head(3)
    early.loc[1, "status"] = "failed"
    with pytest.raises(Refused, match="early open row"):
        check_answers(early, MESSAGES, PROMPT_SHA, MODEL)


def test_counts_the_saved_m3_answers():
    counts = count_answers(pd.read_csv(M3_ANSWERS, dtype=str, keep_default_na=False))
    assert counts["in_list"] == counts["in_list_right"] == 230
    assert counts["in_list_called_none"] == counts["invalid_in_list"] == 0
    assert counts["off_list"] == counts["off_list_caught"] == counts["invalid_off_list"] == 0
    assert counts["off_list_ci95"] is None


def test_counts_the_saved_small_model_answers():
    counts = count_answers(pd.read_csv(MODEL_ANSWERS, dtype=str, keep_default_na=False))
    metrics = json.loads((ROOT / "results/distilbert_varied_metrics.json").read_text())
    assert counts["in_list"] == 230 and counts["in_list_right"] == 194
    accuracy = round(counts["in_list_right"] / counts["in_list"], 4)
    assert accuracy == round(metrics["synthetic_val"]["accuracy"], 4)
    assert counts["off_list"] == 50 and counts["off_list_caught"] == 0
    assert counts["in_list_ci95"][0] < 194 / 230 < counts["in_list_ci95"][1]


def cli(*args, **extra):
    drop = {"OPENROUTER_API_KEY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}
    env = {k: v for k, v in os.environ.items() if k.upper() not in drop} | extra
    opts = {"cwd": ROOT, "env": env, "capture_output": True, "text": True}
    return subprocess.run([sys.executable, str(SCRIPT), *args], **opts)


@pytest.mark.parametrize(
    ("args", "code", "words"),
    [((), 0, ("280", "No call was made")), (("--paid",), 1, ("OPENROUTER_API_KEY",))],
    ids=[NO_FLAG_ID, NO_KEY_ID],
)
def test_without_a_flag_or_a_key_makes_no_call(path, args, code, words):
    got = cli(*args, "--out", str(path))
    assert got.returncode == code and all(w in got.stdout + got.stderr for w in words)
    assert not path.exists()


def test_paid_run_that_cannot_connect_stops_and_cannot_be_scored(path):
    got = cli("--paid", "--out", str(path), OPENROUTER_API_KEY="not-a-key", HTTPS_PROXY=PROXY_URL)
    assert got.returncode == 1
    rows = load_answers(path)
    assert len(rows) == 1 and rows.loc[0, "status"] == "failed" and int(rows.loc[0, "tries"]) == 3
    text = got.stdout + got.stderr
    assert "failed" in text.lower() and "same command" in text.lower() and "not-a-key" not in text
    assert not any(len(t) >= 10 and t in text for t in MESSAGES["text"])
    scored = cli("--score-only", "--out", str(path))
    assert scored.returncode == 1 and "in-list right" not in scored.stdout


def test_real_answers_file():
    if not REAL_ANSWERS.exists():
        pytest.skip("not tested yet: needs the paid run")
    saved = load_answers(REAL_ANSWERS)
    check_answers(saved, MESSAGES, PROMPT_SHA, MODEL)
    done = finished(saved, MESSAGES)
    assert done
    assert not has_text(REAL_ANSWERS)
    with REAL_ANSWERS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    in_list = [r for r in rows if r["gold"] != ""]
    off_list = [r for r in rows if r["gold"] == ""]

    def count(group, pred=None):
        return sum(r["predicted"] == (r["gold"] if pred is None else pred) for r in group)

    expected = [
        f"in-list right: {count(in_list)} of {len(in_list)}",
        f"in-list called none: {count(in_list, 'none_of_these')}",
        f"off-list caught: {count(off_list, 'none_of_these')} of {len(off_list)}",
        f"invalid answers: {count(in_list, '')} in-list, {count(off_list, '')} off-list",
    ]
    got = cli("--score-only")
    assert got.returncode == 0 and all(line in got.stdout for line in expected)


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_LLM") != "1",
    reason="live test costs about $0.004; set RUN_LIVE_LLM=1 to run it",
)
def test_live_answers_are_saved_and_not_paid_twice(path):
    frame = pd.concat([MESSAGES.head(2), MESSAGES.tail(1)])
    llm = OpenRouterLlm(os.environ.get("OPENROUTER_API_KEY", ""))
    kw = {"prompt_sha256": PROMPT_SHA, "model": MODEL, "max_usd": 0.50}
    reason = run(frame, llm, path, max_tries=2, **kw)
    rows = load_answers(path)
    assert reason and "tries limit" in reason.lower()
    assert len(rows) == 2 and set(rows["status"]) == {"ok"} and (rows["cost_usd"] > 0).all()
    before = path.read_text(encoding="utf-8").splitlines()
    assert run(frame, llm, path, max_tries=10, **kw) == ""
    after = load_answers(path)
    assert len(after) == 3 and bool(after["status"].isin(("ok", "invalid")).all())
    assert path.read_text(encoding="utf-8").splitlines()[:3] == before
    with pytest.raises(Refused):
        run(frame, llm, path, max_tries=10, **kw)
    assert not has_text(path)
