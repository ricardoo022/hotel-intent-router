"""M4 X1: the misses and wrong picks of the two weak reservation intents."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.errors import WEAK_INTENTS, intent_errors

CHANGE, CANCEL = WEAK_INTENTS


def _frame() -> pd.DataFrame:
    rows = [
        # text, gold, predicted, confidence, set
        ("c1", CHANGE, CHANGE, 0.9, "synthetic_val"),
        ("c2 miss", CHANGE, CANCEL, 0.6, "synthetic_val"),
        ("c3 miss", CHANGE, "book_hotel", 0.4, "synthetic_val"),
        ("x1 cancel ok", CANCEL, CANCEL, 0.95, "synthetic_val"),
        ("x2 miss", CANCEL, CHANGE, 0.5, "synthetic_val"),
        ("b1 book as change", "book_hotel", CHANGE, 0.7, "synthetic_val"),
        ("off b", "", CANCEL, 0.5, "synthetic_val"),
        ("off a", "", CANCEL, 0.5, "synthetic_val"),
        ("off low", "", CANCEL, 0.3, "synthetic_val"),
        ("bit miss", CHANGE, "book_hotel", 0.1, "bitext_val"),
        ("probe miss", CANCEL, "book_hotel", 0.1, "synthetic_val_probes"),
        ("bit wrong", "book_hotel", CANCEL, 0.1, "bitext_val"),
    ]
    return pd.DataFrame(rows, columns=["text", "gold", "predicted", "confidence", "set"])


def test_missed_lists_gold_rows_predicted_otherwise():
    result = intent_errors(_frame())["intents"]
    assert [r["text"] for r in result[CHANGE]["missed"]] == ["c3 miss", "c2 miss"]
    assert [r["text"] for r in result[CANCEL]["missed"]] == ["x2 miss"]
    assert result[CHANGE]["missed"][0] == {
        "text": "c3 miss",
        "gold": CHANGE,
        "predicted": "book_hotel",
        "confidence": 0.4,
    }


def test_wrongly_picked_includes_off_list():
    wrong = intent_errors(_frame())["intents"][CANCEL]["wrongly_picked"]
    off = [r for r in wrong if r["text"] == "off a"]
    assert off == [{"text": "off a", "gold": "off_list", "predicted": CANCEL, "confidence": 0.5}]
    assert {r["gold"] for r in wrong} == {"off_list", CHANGE}


def test_sorted_by_confidence_then_text():
    wrong = intent_errors(_frame())["intents"][CANCEL]["wrongly_picked"]
    assert [r["text"] for r in wrong] == ["off low", "off a", "off b", "c2 miss"]


def test_only_the_named_set():
    result = intent_errors(_frame())
    texts = [
        r["text"]
        for v in result["intents"].values()
        for k in ("missed", "wrongly_picked")
        for r in v[k]
    ]
    assert not {"bit miss", "probe miss", "bit wrong"} & set(texts)
    assert result["set"] == "synthetic_val"
    assert result["rows"] == 9
    other = intent_errors(_frame(), set_name="bitext_val")
    assert other["rows"] == 2
    assert [r["text"] for r in other["intents"][CHANGE]["missed"]] == ["bit miss"]


def test_gold_rows_counted():
    result = intent_errors(_frame())["intents"]
    assert result[CHANGE]["gold_rows"] == 3
    assert result[CANCEL]["gold_rows"] == 2
    assert list(result) == [CHANGE, CANCEL]


def test_bad_input_raises():
    with pytest.raises(ValueError):
        intent_errors(_frame().drop(columns=["confidence"]))
    with pytest.raises(ValueError):
        intent_errors(_frame(), set_name="nope")
    with pytest.raises(ValueError):
        intent_errors(_frame(), intents=["not_an_intent"])


def test_confidence_rounded_to_6_decimals():
    frame = _frame()
    frame.loc[frame.text == "c2 miss", "confidence"] = 0.1234567891
    result = intent_errors(frame)
    confidences = [
        row["confidence"]
        for found in result["intents"].values()
        for kind in ("missed", "wrongly_picked")
        for row in found[kind]
    ]
    assert 0.123457 in confidences


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts/13_weak_intents.py"
    spec = importlib.util.spec_from_file_location("weak_intents_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _csv(tmp_path: Path) -> Path:
    path = tmp_path / "predictions.csv"
    _frame().to_csv(path, index=False)
    return path


def test_script_writes_and_prints(tmp_path, capsys):
    out = tmp_path / "out.json"
    assert _load_script().main(["--predictions", str(_csv(tmp_path)), "--out", str(out)]) == 0
    expected = intent_errors(pd.read_csv(_csv(tmp_path), keep_default_na=False))
    assert json.loads(out.read_text(encoding="utf-8")) == expected
    printed = capsys.readouterr().out
    assert f"{CHANGE}: gold 3, missed 2, wrongly picked 2" in printed
    assert f"{CANCEL}: gold 2, missed 1, wrongly picked 4" in printed
    assert f"  missed 0.4 gold={CHANGE} predicted=book_hotel | c3 miss" in printed
    assert f"  wrongly picked 0.3 gold=off_list predicted={CANCEL} | off low" in printed


def test_script_is_byte_identical_on_rerun(tmp_path):
    script, predictions = _load_script(), _csv(tmp_path)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    script.main(["--predictions", str(predictions), "--out", str(first)])
    script.main(["--predictions", str(predictions), "--out", str(second)])
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes().endswith(b"\n")


def test_script_exits_1_on_a_bad_file(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("text,gold\nx,y\n")
    assert _load_script().main(["--predictions", str(bad), "--out", str(tmp_path / "o.json")]) == 1
    assert "missing columns" in capsys.readouterr().out


def test_script_never_opens_test_files(tmp_path):
    predictions = _csv(tmp_path)
    (tmp_path / "synthetic_test.csv").write_text("text,gold\n")
    script = _load_script()
    opened: list[str] = []
    watching = [True]

    def hook(event, args):
        if watching[0] and event == "open" and isinstance(args[0], str | Path):
            opened.append(str(args[0]))

    sys.addaudithook(hook)
    try:
        script.main(["--predictions", str(predictions), "--out", str(tmp_path / "o.json")])
    finally:
        watching[0] = False
    assert any(p.startswith(str(tmp_path)) for p in opened)
    assert not any("synthetic_test" in p or "bitext_test" in p for p in opened)


def test_script_exits_1_on_missing_predictions(tmp_path, capsys):
    missing = tmp_path / "nope.csv"
    out = tmp_path / "o.json"
    assert _load_script().main(["--predictions", str(missing), "--out", str(out)]) == 1
    assert "nope.csv" in capsys.readouterr().out


def test_script_exits_1_on_missing_out_folder(tmp_path, capsys):
    out = tmp_path / "no_such_dir" / "o.json"
    assert _load_script().main(["--predictions", str(_csv(tmp_path)), "--out", str(out)]) == 1
    assert "no_such_dir" in capsys.readouterr().out
