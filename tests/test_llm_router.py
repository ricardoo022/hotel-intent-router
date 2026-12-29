"""M3 E1: the LLM router: pure functions, recorded files, a real closed-port failure."""

import importlib.util
import json
import re
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_router.compare import RESAMPLES, bootstrap_macro_f1_ci
from hotel_router.labels import INTENTS

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts/07_llm_router.py"

spec = importlib.util.spec_from_file_location("llm_router", SCRIPT)
router = importlib.util.module_from_spec(spec)
spec.loader.exec_module(router)

DISTILBERT = {"macro_f1": 0.5, "ci95": [0.4, 0.6]}
PROXY_URL = "http://127.0.0.1:1"  # nothing listens
KEY = "sk-test-0123456789"


def proxy_opener():
    proxy = urllib.request.ProxyHandler({"https": PROXY_URL})
    return urllib.request.build_opener(proxy).open


# --- the answer and the prompt ---


def test_schema_is_limited_to_the_intents():
    schema = router.Answer.model_json_schema()
    assert schema["properties"]["intent"]["enum"] == list(INTENTS)
    assert schema["required"] == ["intent"]
    assert schema["additionalProperties"] is False


def test_parse_answer_valid():
    assert router.parse_answer('{"intent": "check_in"}') == "check_in"


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "check_in",
        '```json\n{"intent": "check_in"}\n```',
        '{"intent": "order_taxi"}',
        '{"intent": "Check_In"}',
        '{"intent": "check_in", "why": "x"}',
    ],
)
def test_parse_answer_invalid(content):
    assert router.parse_answer(content) == ""


def test_prompt_has_one_line_per_intent():
    lines = [line for line in router.PROMPT.splitlines() if line.startswith("- ")]
    assert len(lines) == 23
    for intent in INTENTS:
        assert sum(line.startswith(f"- {intent}: ") for line in lines) == 1


def test_prompt_examples_come_from_the_guide():
    guide = (ROOT / "docs/labelling-guide.md").read_text(encoding="utf-8")
    examples = [q for q in re.findall(r'"([^"\n]*)"', router.PROMPT) if len(q) > 15]
    assert examples
    assert [q for q in examples if q not in guide] == []


def test_request_body():
    body = router.request_body("abc")
    assert set(body) == {"model", "temperature", "messages", "response_format", "provider"}
    assert body["model"] == "google/gemini-3.8-flash"
    assert body["temperature"] == 0
    assert body["messages"] == [
        {"role": "system", "content": router.PROMPT},
        {"role": "user", "content": "abc"},
    ]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "strict": True,
            "schema": router.Answer.model_json_schema(),
        },
    }
    assert body["provider"] == {"require_parameters": True}


def test_request_body_has_no_gold_or_extra_fields():
    body = router.request_body("abc")
    assert "gold" not in json.dumps(body)
    assert "SENTINEL" not in json.dumps(body)


# --- one real failure without a paid call ---


def test_try_once_against_a_closed_port_raises_technical_error():
    request = urllib.request.Request(
        router.URL,
        data=json.dumps(router.request_body("abc")).encode("utf-8"),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(router.TechnicalError, match="connection failed"):
        router._try_once(request, proxy_opener())


# --- the key is never shown ---


@pytest.mark.parametrize(
    "key",
    [f"{KEY} 0123", f"{KEY}\r\n0123", f"{KEY}\t0123", f"{KEY}\x070123"],
    ids=["space", "crlf_inside", "tab", "control"],
)
def test_main_rejects_a_malformed_key(key, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", key)
    out = tmp_path / "out"
    assert router.main(["--out-dir", str(out)]) == 1
    captured = capsys.readouterr()
    printed = captured.out + captured.err
    assert "no call was made" in printed
    assert "0123" not in printed
    assert not out.exists()


def test_main_without_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    out = tmp_path / "out"
    assert router.main(["--out-dir", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "OPENROUTER_API_KEY" in printed and "no call was made" in printed
    assert not out.exists()


# --- the score and its helpers ---


def test_read_predictions_keeps_missing_cost_apart_from_zero(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text(
        "text,gold,predicted,confidence,set,cost_usd,response_seconds\n"
        "a,check_in,check_in,,synthetic_val,,1.0\n"
        "b,check_in,check_in,,synthetic_val,0.0,2.0\n",
        encoding="utf-8",
    )
    back = router.read_predictions(path)
    assert pd.isna(back.cost_usd[0])
    assert back.cost_usd[1] == 0.0


def test_score():
    gold = ["check_in", "check_out", "invoices", "invoices"]
    predicted = ["check_in", "", "invoices", "get_refund"]
    table = pd.DataFrame(
        {
            "gold": gold,
            "predicted": predicted,
            "cost_usd": pd.array([0.1, None, 0.0, 0.2], dtype="Float64"),
            "response_seconds": [1.0, 2.0, 3.0, 10.0],
        }
    )
    got = router.score(table, DISTILBERT)
    expected = bootstrap_macro_f1_ci(gold, predicted)
    assert got["rows"] == 4
    assert got["accuracy"] == 0.5
    assert got["macro_f1"] == expected["macro_f1"]
    assert got["ci95"] == expected["ci95"]
    assert got["bootstrap"] == {"resamples": RESAMPLES, "seed": 42}
    assert got["invalid"] == 1
    assert got["cost_usd"] == {
        "total": 0.3,
        "average": 0.1,
        "rows_with_cost": 3,
        "rows_without_cost": 1,
    }
    assert got["response_seconds"] == {
        "median": 2.5,
        "p95": round(float(np.percentile([1.0, 2.0, 3.0, 10.0], 95)), 3),
    }
    gap = round((expected["macro_f1"] - 0.5) * 100, 2)
    assert got["gap_to_distilbert"] == {
        "llm": expected,
        "distilbert_seed42": DISTILBERT,
        "gap_points": gap,
        "band": router.band(gap),
    }
    json.dumps(got)


def test_score_without_any_cost():
    table = pd.DataFrame(
        {
            "gold": ["check_in"],
            "predicted": ["check_in"],
            "cost_usd": pd.array([None], dtype="Float64"),
            "response_seconds": [1.0],
        }
    )
    assert router.score(table, DISTILBERT)["cost_usd"] == {
        "total": None,
        "average": None,
        "rows_with_cost": 0,
        "rows_without_cost": 1,
    }


@pytest.mark.parametrize(
    ("gap", "expected"),
    [
        (-4.0, "pass"),
        (2.94, "pass"),
        (2.96, "about 5, inconclusive"),
        (3.0, "about 5, inconclusive"),
        (7.0, "about 5, inconclusive"),
        (7.06, "miss"),
    ],
)
def test_band(gap, expected):
    assert router.band(gap) == expected


def test_score_only_on_real_copies_reproduces_the_committed_meta(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    for name in ("llm_predictions_val.csv", "llm_val_meta.json", "distilbert_metrics.json"):
        (results / name).write_bytes((ROOT / "results" / name).read_bytes())
    before = (results / "llm_val_meta.json").read_bytes()
    args = ["--score-only", "--results-dir", str(results), "--out-dir", str(results)]
    assert router.main(args) == 0
    assert (results / "llm_val_meta.json").read_bytes() == before


def test_summary_warns_about_a_zero_width_interval():
    base = json.loads((ROOT / "results" / router.META_FILE).read_text(encoding="utf-8"))
    line = "Every row is right, so the bootstrap interval has zero width; it is not certainty."
    assert base["metrics"]["accuracy"] == 1.0
    assert line in router.summary(base).splitlines()
    changed = json.loads(json.dumps(base))
    changed["metrics"]["accuracy"] = 0.9957
    assert line not in router.summary(changed).splitlines()


# --- the recorded run (committed files; assertions show no message text) ---


def recorded_meta() -> dict:
    return json.loads((ROOT / "results" / router.META_FILE).read_text(encoding="utf-8"))


def recorded_predictions() -> pd.DataFrame:
    return router.read_predictions(ROOT / "results" / router.PREDICTIONS_FILE)


def normalised(message: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", message.lower()))


def test_script_settings_are_the_recorded_ones():
    meta = recorded_meta()
    assert router.PROMPT == meta["prompt"]
    assert router.MODEL == meta["model"]
    assert router.TEMPERATURE == meta["temperature"]


def test_recorded_metrics_come_from_the_recorded_predictions():
    got = router.score(recorded_predictions(), router.distilbert_score(ROOT / "results"))
    assert got == recorded_meta()["metrics"]


def test_recorded_rows_are_the_in_list_val_rows():
    recorded = recorded_predictions()
    expected = router.in_list_rows(ROOT / "data/processed")
    same_count = len(recorded) == len(expected)
    assert same_count
    for column in ["text", "gold"]:
        same = recorded[column].to_list() == expected[column].to_list()
        assert same, f"{column} differs from synthetic val"
    only_val = bool((recorded["set"] == "synthetic_val").all())
    assert only_val
    no_confidence = bool((recorded["confidence"] == "").all())
    assert no_confidence


def test_prompt_does_not_leak_val_messages():
    messages = [normalised(t) for t in router.in_list_rows(ROOT / "data/processed")["text"]]
    prompt = normalised(router.PROMPT)
    copied = sum(len(m.split()) >= 3 and m in prompt for m in messages)
    assert copied == 0
    examples = [normalised(q) for q in re.findall(r'"([^"\n]*)"', router.PROMPT) if len(q) >= 12]
    count = len(examples)
    assert count == 26
    highest = max(SequenceMatcher(None, m, e).ratio() for m in messages for e in examples)
    below = bool(highest < 0.8)
    assert below
    as_recorded = bool(round(highest, 3) == 0.769)
    assert as_recorded


def test_real_distilbert_score_has_the_keys():
    got = router.distilbert_score(ROOT / "results")
    assert {"macro_f1", "ci95"} <= set(got)
