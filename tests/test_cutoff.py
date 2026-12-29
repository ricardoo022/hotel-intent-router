"""M7 X1: join, table and choice on the real validation files; no fakes, no text."""

import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.cutoff import CANDIDATES, Refused, choose, join, table_row
from hotel_router.llm_backup import load_answers

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("cutoff_cli", ROOT / "scripts/23_cutoff.py")
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)
SAVED = ROOT / "results/m7_cutoff.json"
MODEL_FILE = ROOT / "results/distilbert_varied_predictions_val_scaled.csv"
E1_FILE = ROOT / "results/m7_llm_backup_val.csv"
M3_FILE = ROOT / "results/llm_predictions_val.csv"


def read_model(path=MODEL_FILE):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_candidates_are_the_plan_list():
    assert CANDIDATES == (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def test_join_real_files():
    model, answers = read_model(), load_answers(E1_FILE)
    joined = join(model, answers)
    assert len(joined) == 280, "row count"
    assert (joined["gold"] != "").sum() == 230, "in-list count"
    assert "text" not in joined.columns, "text must be dropped"
    assert joined["id"].is_unique, "ids unique"
    assert list(joined["id"]) == list(answers["id"]), "answers order"
    assert list(joined["gold"]) == list(answers["gold"]), "gold vs answers"
    assert sorted(joined["gold"]) == sorted(model["gold"]), "gold vs model"


def _m3(tmp_path):
    return read_model(), load_answers(M3_FILE)


def _failed_last(tmp_path):
    answers = load_answers(E1_FILE)
    answers.loc[answers.index[-1], "status"] = "failed"
    return read_model(), answers


def _short(tmp_path):
    return read_model(), load_answers(E1_FILE).iloc[:-1]


def _gold_changed(tmp_path):
    model = read_model()
    model.loc[0, "gold"] = "x_changed" if model.loc[0, "gold"] != "x_changed" else "y"
    return model, load_answers(E1_FILE)


def _duplicated(tmp_path):
    model = read_model()
    return pd.concat([model, model.iloc[[0]]], ignore_index=True), load_answers(E1_FILE)


@pytest.mark.parametrize("make", [_m3, _failed_last, _short, _gold_changed, _duplicated])
def test_refuses_files_that_do_not_match(make, tmp_path):
    with pytest.raises(Refused):
        join(*make(tmp_path))


@pytest.fixture(scope="module")
def joined():
    return join(read_model(), load_answers(E1_FILE))


@pytest.fixture(scope="module")
def all_rows(joined):
    return [table_row(joined, c) for c in CANDIDATES]


def _by_hand():
    """Per candidate: in-list right, in-list sent, off-list sent, off-list caught, gap, cost.
    Straight from the two files with `csv` and `hashlib`, no project code."""
    with MODEL_FILE.open(newline="", encoding="utf-8") as f:
        model = {hashlib.sha256(r["text"].encode()).hexdigest()[:12]: r for r in csv.DictReader(f)}
    with E1_FILE.open(newline="", encoding="utf-8") as f:
        e1 = list(csv.DictReader(f))
    counts = {}
    for cutoff in CANDIDATES:
        right = sent_in = off_sent = caught = 0
        for a in e1:
            m = model[a["id"]]
            keep = float(m["confidence"]) >= cutoff
            answer = m["predicted"] if keep else a["predicted"]
            if a["gold"]:
                right += answer == a["gold"]
                sent_in += not keep
            elif not keep:
                off_sent += 1
                caught += a["predicted"] == "none_of_these"
        n_in = sum(1 for a in e1 if a["gold"])
        llm_right = sum(1 for a in e1 if a["gold"] and a["predicted"] == a["gold"])
        gap = round((llm_right - right) / n_in * 100, 2)
        costs = {True: [], False: []}
        for a in e1:
            sent = float(model[a["id"]]["confidence"]) < cutoff
            costs[bool(a["gold"])].append(float(a["cost_usd"] or 0) if sent else 0.0)
        in_mean = math.fsum(costs[True]) / len(costs[True])
        off_mean = math.fsum(costs[False]) / len(costs[False])
        cost = 1000 * (0.8 * in_mean + 0.2 * off_mean)
        counts[cutoff] = (right, sent_in, off_sent, caught, gap, cost)
    return counts


def test_rows_match_an_independent_count(all_rows):
    hand = _by_hand()
    for row in all_rows:
        got = (
            row["in_list_right"],
            row["sent_in_list"],
            row["off_list_sent"],
            row["off_list_caught"],
        )
        want = hand[row["cutoff"]]
        assert got == want[:4], f"count differs at {row['cutoff']}"
        assert row["gap_points"] == want[4], f"gap differs at {row['cutoff']}"
        assert abs(row["cost_per_1000_usd"] - want[5]) < 5.1e-5, f"cost differs at {row['cutoff']}"


def test_sent_at_090_is_74(all_rows):
    row = next(r for r in all_rows if r["cutoff"] == 0.90)
    assert row["sent_in_list"] == 74, "plan says 74 in-list sent at 0.90"


def test_choose_takes_the_highest_meeting(all_rows):
    meeting = [r["cutoff"] for r in all_rows if r["meets"]]
    assert meeting, "some cut-off must meet the limits for this test"
    assert choose(all_rows) == max(meeting)
    assert choose(all_rows[::-1]) == max(meeting), "order must not matter"


def test_choose_none_meeting_is_none(all_rows):
    failing = [r for r in all_rows if r["cutoff"] in (0.60, 0.65, 0.95)]
    if any(r["meets"] for r in failing):
        pytest.skip("one of 0.60, 0.65, 0.95 meets the limits; the plan said none does")
    assert choose(failing) is None


def test_one_changed_answer_moves_the_count(joined, all_rows, tmp_path):
    answers = load_answers(E1_FILE)
    conf = dict(zip(joined["id"], joined["confidence"], strict=True))
    pick = next(
        (i, conf[r["id"]])
        for i, r in enumerate(answers.to_dict("records"))
        if r["gold"]
        and r["predicted"] == r["gold"]
        and 0.62 < conf[r["id"]] < 0.93
        and conf[r["id"]] not in CANDIDATES
    )
    other = (
        "book_hotel" if answers.loc[pick[0], "gold"] != "book_hotel" else "cancel_hotel_reservation"
    )
    answers.loc[pick[0], "predicted"] = other
    path = tmp_path / "changed.csv"
    answers.astype(str).to_csv(path, index=False)
    changed = join(read_model(), load_answers(path))
    for before, cutoff in zip(all_rows, CANDIDATES, strict=True):
        after = table_row(changed, cutoff)
        want = 1 if pick[1] < cutoff else 0
        assert before["in_list_right"] - after["in_list_right"] == want, f"at {cutoff}"


def test_a_confidence_equal_to_the_cutoff_is_kept(joined, tmp_path):
    model = read_model()
    row = next(i for i, c in enumerate(model["confidence"]) if 0.8 < float(c) < 0.9)
    gold = model.loc[row, "gold"]
    model.loc[row, "confidence"] = "0.9"
    changed = join(model, load_answers(E1_FILE))
    before, after = table_row(joined, 0.90), table_row(changed, 0.90)
    in_list = 1 if gold else 0
    assert before["sent_in_list"] - after["sent_in_list"] == in_list, "in-list sent"
    assert before["off_list_sent"] - after["off_list_sent"] == 1 - in_list, "off-list sent"


def test_off_list_is_caught_only_when_sent_and_called_none(joined, tmp_path):
    answers = load_answers(E1_FILE)
    conf = dict(zip(joined["id"], joined["confidence"], strict=True))
    row = next(
        i
        for i, r in enumerate(answers.to_dict("records"))
        if not r["gold"] and r["predicted"] == "none_of_these" and 0.62 < conf[r["id"]] < 0.93
    )
    answers.loc[row, "predicted"] = "book_hotel"
    path = tmp_path / "changed.csv"
    answers.astype(str).to_csv(path, index=False)
    changed = join(read_model(), load_answers(path))
    for cutoff in CANDIDATES:
        want = 1 if conf[answers.loc[row, "id"]] < cutoff else 0
        drop = (
            table_row(joined, cutoff)["off_list_caught"]
            - table_row(changed, cutoff)["off_list_caught"]
        )
        assert drop == want, f"at {cutoff}"


def test_cli_writes_the_same_bytes_twice(tmp_path, capsys):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert cli.main(["--out", str(first)]) == 0
    assert cli.main(["--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes(), "bytes differ between runs"
    assert first.read_bytes().endswith(b"}\n"), "final newline"


def test_cli_check_passes_on_the_committed_file(capsys):
    assert cli.main(["--check"]) == 0, "committed file differs from a fresh run"
    assert "chosen:" in capsys.readouterr().out


def test_cli_check_fails_on_a_changed_copy(tmp_path):
    saved = json.loads(SAVED.read_text())
    saved["rows"][0]["in_list_right"] += 1
    copy = tmp_path / "changed.json"
    copy.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    assert cli.main(["--check", "--out", str(copy)]) == 1


def test_records_the_path_it_read(tmp_path, capsys):
    answers = tmp_path / "answers_copy.csv"
    answers.write_bytes(E1_FILE.read_bytes())
    out = tmp_path / "cutoff.json"
    assert cli.main(["--answers", str(answers), "--out", str(out)]) == 0
    written = json.loads(out.read_text())
    assert written["sources"]["answers"]["path"] == str(answers)
    assert written["sources"]["model"]["path"] == "results/" + MODEL_FILE.name
    assert (
        written["sources"]["answers"]["sha256"] == hashlib.sha256(answers.read_bytes()).hexdigest()
    )


def test_check_ignores_where_the_same_file_lives(tmp_path, capsys):
    before = SAVED.read_bytes()
    answers = tmp_path / "answers_copy.csv"
    answers.write_bytes(E1_FILE.read_bytes())
    assert cli.main(["--check", "--answers", str(answers)]) == 0
    assert "same as" in capsys.readouterr().out
    assert SAVED.read_bytes() == before


def test_json_keys():
    saved = json.loads(SAVED.read_text())
    assert set(saved) == {
        "candidates", "limits", "rule", "chosen", "in_list", "off_list",
        "llm_alone_in_list_right", "off_list_share_for_cost", "sources", "rows",
    }  # fmt: skip
    assert set(saved["limits"]) == {"min_in_list_right", "max_sent_in_list"}
    assert saved["limits"] == {"min_in_list_right": 219, "max_sent_in_list": 76}
    assert saved["off_list_share_for_cost"] == 0.2
    assert set(saved["sources"]["model"]) == {"path", "sha256"}
    assert len(saved["rows"]) == 8
    for row in saved["rows"]:
        assert set(row) == {
            "cutoff", "in_list_right", "in_list_ci95", "gap_points", "sent_in_list",
            "sent_share", "off_list_sent", "off_list_caught", "cost_per_1000_usd", "meets",
        }  # fmt: skip
