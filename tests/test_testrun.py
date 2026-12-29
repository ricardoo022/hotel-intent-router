"""M4 E1: frozen guard and test loading. Made-up files in tmp_path only, never a real test file."""

import dataclasses
import hashlib
import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hotel_router import testrun
from hotel_router.labels import INTENTS

ROOT = Path(__file__).resolve().parent.parent


def load_script():
    spec = importlib.util.spec_from_file_location("test_run", ROOT / "scripts/16_test_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load_script()

FILES = {
    "bitext_test.csv": "text,intent\nzebra umbrella,check_in\nNone,check_out\n",
    "synthetic_test.csv": (
        "text,intent,off_list_kind\npurple kettle,invoices,\ngiraffe lecture,,unrelated\n"
    ),
    "synthetic_test_probes.csv": "text,intent,shortcut\nmarmalade,check_menu,menu\n",
}
HASH_FIELDS = {
    "bitext_test.csv": "test_file_sha_bitext",
    "synthetic_test.csv": "test_file_sha_synthetic",
    "synthetic_test_probes.csv": "test_file_sha_probes",
}
WEIGHTS = b"made-up weights"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    processed, model = tmp_path / "processed", tmp_path / "model"
    processed.mkdir()
    model.mkdir()
    for name, content in FILES.items():
        (processed / name).write_text(content, encoding="utf-8")
    (model / "model.safetensors").write_bytes(WEIGHTS)
    hashes = {HASH_FIELDS[name]: sha(content.encode()) for name, content in FILES.items()}
    fake = dataclasses.replace(testrun.frozen, distilbert_weights_sha256=sha(WEIGHTS), **hashes)
    monkeypatch.setattr(testrun, "frozen", fake)
    monkeypatch.setattr(
        testrun,
        "EXPECTED_ROWS",
        {"bitext_test": 2, "synthetic_test": 2, "synthetic_test_probes": 1},
    )
    return processed, model


@pytest.mark.parametrize("name", FILES)
def test_guard_rejects_changed_test_file(dirs, name):
    processed, model = dirs
    testrun.check_frozen_files(processed, model)
    data = (processed / name).read_bytes()
    (processed / name).write_bytes(data[:-1] + b" ")
    with pytest.raises(ValueError, match=name):
        testrun.check_frozen_files(processed, model)


def test_guard_rejects_changed_weights(dirs):
    processed, model = dirs
    (model / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="model.safetensors"):
        testrun.check_frozen_files(processed, model)


def test_load_test_columns_and_order(dirs):
    frame = testrun.load_test(dirs[0])
    assert list(frame.columns) == ["text", "gold", "set", "shortcut", "row", "off_list_kind"]
    assert list(frame["set"]) == ["bitext_test"] * 2 + ["synthetic_test"] * 2 + [
        "synthetic_test_probes"
    ]
    assert list(frame["row"]) == [0, 1, 0, 1, 0]
    assert list(frame["text"]) == [
        "zebra umbrella",
        "None",
        "purple kettle",
        "giraffe lecture",
        "marmalade",
    ]
    assert list(frame["gold"]) == ["check_in", "check_out", "invoices", "", "check_menu"]
    assert list(frame["shortcut"]) == ["", "", "", "", "menu"]
    assert list(frame["off_list_kind"]) == ["", "", "", "unrelated", ""]


def test_load_test_never_reads_tags(dirs):
    processed = dirs[0]
    assert "tags" not in (processed / "bitext_test.csv").read_text().splitlines()[0]
    assert len(testrun.load_test(processed)) == 5
    (processed / "bitext_test.csv").write_text(
        "text,intent,tags\nzebra umbrella,check_in,BQ\nNone,check_out,Z\n", encoding="utf-8"
    )
    assert "tags" not in testrun.load_test(processed).columns


@pytest.mark.parametrize(
    "name, content",
    [
        ("bitext_test.csv", "text,intent\nzebra umbrella,check_in\n"),
        ("bitext_test.csv", "text,intent\nzebra umbrella,check_in\nwaffle,not_an_intent\n"),
        ("bitext_test.csv", "text,intent\nzebra umbrella,check_in\nwaffle,\n"),
        ("synthetic_test_probes.csv", "text,intent,shortcut\nmarmalade,,menu\n"),
    ],
    ids=["wrong_count", "unknown_intent", "off_list_bitext", "off_list_probes"],
)
def test_load_test_rejects_wrong_count_and_unknown_intent(dirs, name, content):
    (dirs[0] / name).write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        testrun.load_test(dirs[0])


# --- the local run and the rehearsal ---

SEEDS = (42, 43, 44, 45, 46)
OUTPUTS = (
    "predictions_distilbert_test.csv",
    "predictions_baseline_test.csv",
    "m4_test_extra.csv",
    "m4_test_run.json",
)
MESSAGES = ("zebra umbrella", "purple kettle", "giraffe lecture", "marmalade")
TRAIN = (
    "text,intent\n"
    "zebra zebra,check_in\nzebra stripes,check_in\n"
    "kettle pot,invoices\nkettle lid,invoices\n"
)


def fake_logits(model_dir, texts, settings) -> torch.Tensor:
    logits = torch.zeros((len(texts), len(INTENTS)), dtype=torch.float64)
    for row, text in enumerate(texts):
        logits[row, len(text) % len(INTENTS)] = 3.0
    return logits


@pytest.fixture
def run_dirs(dirs, tmp_path, monkeypatch):
    processed = dirs[0]
    models, results, out = tmp_path / "models", tmp_path / "results", tmp_path / "out"
    results.mkdir()
    calibration = {}
    for seed in SEEDS:
        model = models / f"distilbert_varied_seed{seed}"
        model.mkdir(parents=True)
        data = WEIGHTS if seed == 42 else f"weights {seed}".encode()
        (model / "model.safetensors").write_bytes(data)
        temperature = 1.5 + (seed - 42) / 10
        calibration[str(seed)] = {"temperature": temperature, "weights_sha256": sha(data)}
    (results / "m4_seed_calibration.json").write_text(json.dumps(calibration))
    raw = tmp_path / "raw.csv"
    raw.write_bytes(b"made-up raw")
    report = {"bitext": {"raw_file_sha256": sha(b"made-up raw")}}
    (results / "data_report.json").write_text(json.dumps(report))
    (processed / "bitext_varied_train.csv").write_text(TRAIN)
    (processed / "varied_train.csv").write_text("text\nzebra crossing\n")

    monkeypatch.setattr(testrun, "git_commit", lambda root: "abc123")
    monkeypatch.setattr(testrun, "build_reference", lambda raw, train: None)
    monkeypatch.setattr(
        testrun, "near_mask", lambda ref, texts, varied: np.array(["zebra" in t for t in texts])
    )
    monkeypatch.setattr(script, "compute_logits", fake_logits)
    return processed, models, results, out, raw


def local(run_dirs, out=None) -> int:
    processed, models, results, default_out, raw = run_dirs
    return script.main(
        ["local", "--model-root", str(models), "--raw", str(raw)]
        + ["--processed-dir", str(processed), "--results-dir", str(results)]
        + ["--out-dir", str(out or default_out)]
    )


def test_score_distilbert_applies_temperature(dirs):
    rows = testrun.load_test(dirs[0])
    logits = fake_logits(None, list(rows["text"]), None)
    predictions, raw = testrun.score_distilbert(rows, logits, 2.0, 43)
    top = logits.argmax(dim=1)
    assert list(predictions["predicted"]) == [INTENTS[i] for i in top]
    assert predictions["confidence"].to_numpy() == pytest.approx(
        torch.softmax(logits / 2.0, dim=1).max(dim=1).values.numpy(), abs=1e-6
    )
    assert raw == pytest.approx(torch.softmax(logits, dim=1).max(dim=1).values.numpy(), abs=1e-6)
    assert list(predictions.columns) == list(testrun.frozen.predictions_columns)
    assert set(predictions["seed"]) == {43}


def test_score_baseline_columns(dirs, run_dirs):
    rows = testrun.load_test(dirs[0])
    train = pd.read_csv(run_dirs[0] / "bitext_varied_train.csv")
    predictions = testrun.score_baseline(rows, train)
    assert list(predictions.columns) == list(testrun.frozen.predictions_columns)
    assert set(predictions["seed"]) == {42}
    assert len(predictions) == len(rows)


def test_local_writes_the_four_files(run_dirs):
    assert local(run_dirs) == 0
    out = run_dirs[3]
    distil = pd.read_csv(out / OUTPUTS[0], keep_default_na=False)
    extra = pd.read_csv(out / OUTPUTS[2], keep_default_na=False)
    assert len(distil) == len(extra) == 25
    assert list(distil["set"]) == list(extra["set"])
    assert list(distil["seed"]) == list(extra["seed"])
    assert list(extra.columns) == ["set", "row", "seed", "confidence_raw", "near", "off_list_kind"]
    assert list(extra["near"][:3]) == [True, False, False]
    record = json.loads((out / OUTPUTS[3]).read_text())
    assert record["commit"] == "abc123"
    assert record["near"] == {"bitext_test": 1, "synthetic_test": 0, "synthetic_test_probes": 0}
    for seed in SEEDS:
        # fake_logits: one logit of 3, the rest 0, divided by that seed's own temperature
        top = np.exp(3 / (1.5 + (seed - 42) / 10))
        confidence = distil[distil["seed"] == seed]["confidence"].to_numpy()
        assert confidence == pytest.approx(top / (top + len(INTENTS) - 1), abs=1e-6)


def test_local_refuses_existing_output(run_dirs, monkeypatch):
    out = run_dirs[3]
    out.mkdir()
    (out / OUTPUTS[1]).write_text("first run\n")
    for name in ("load_test", "check_frozen_files"):
        monkeypatch.setattr(testrun, name, lambda *args: pytest.fail("read"))
    assert local(run_dirs) == 1
    assert sorted(p.name for p in out.iterdir()) == [OUTPUTS[1]]


@pytest.mark.parametrize("target", ["test_file", "weights_43", "raw"])
def test_local_stops_on_bad_hash_before_parsing(run_dirs, monkeypatch, target):
    processed, models, _, out, raw = run_dirs
    path = {
        "test_file": processed / "synthetic_test.csv",
        "weights_43": models / "distilbert_varied_seed43/model.safetensors",
        "raw": raw,
    }[target]
    path.write_bytes(path.read_bytes() + b"x")
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("parsed"))
    monkeypatch.setattr(testrun, "build_reference", lambda *args: pytest.fail("parsed"))
    assert local(run_dirs) == 1
    assert not out.exists()


def test_local_writes_nothing_on_midway_error(run_dirs, monkeypatch, capsys):
    def broken(model_dir, texts, settings):
        if model_dir.name.endswith("seed44"):
            raise ValueError(f"cannot encode {texts[0]}")
        return fake_logits(model_dir, texts, settings)

    monkeypatch.setattr(script, "compute_logits", broken)
    assert local(run_dirs) == 1
    assert not run_dirs[3].exists()
    printed = capsys.readouterr()
    assert "ValueError" in printed.out
    assert not any(m in printed.out + printed.err for m in MESSAGES)


def test_local_output_is_byte_identical_twice(run_dirs, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    assert local(run_dirs, first) == 0
    assert local(run_dirs, second) == 0
    for name in OUTPUTS:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_local_prints_no_message_text(run_dirs, capsys):
    assert local(run_dirs) == 0
    printed = capsys.readouterr()
    assert printed.out
    assert not any(m in printed.out + printed.err for m in MESSAGES)


def test_git_commit_refuses_uncommitted_code(tmp_path, monkeypatch):
    answers = {"status": " M src/x.py\n", "rev-parse": "abc123\n"}
    monkeypatch.setattr(
        testrun.subprocess,
        "run",
        lambda args, **kwargs: type("Done", (), {"stdout": answers[args[1]]}),
    )
    with pytest.raises(testrun.Refused, match="uncommitted"):
        testrun.git_commit(tmp_path)
    answers["status"] = ""
    assert testrun.git_commit(tmp_path) == "abc123"


@pytest.fixture
def rehearsal(run_dirs, monkeypatch):
    processed, models, results, _, _ = run_dirs
    (processed / "bitext_val.csv").write_text("text,intent\nzebra stripes,check_in\n")
    (processed / "synthetic_val.csv").write_text(
        "text,intent,off_list_kind\nkettle lid,invoices,\ngiraffe,,unrelated\n"
    )
    (processed / "synthetic_val_probes.csv").write_text(
        "text,intent,shortcut\nmarmalade,check_menu,menu\n"
    )
    monkeypatch.setattr(script, "PROCESSED_DIR", processed)
    rows = testrun.baseline.load_validation(processed)
    train = pd.read_csv(processed / "bitext_varied_train.csv")
    testrun.score_baseline(rows, train).to_csv(
        results / "baseline_varied_predictions_val.csv", index=False
    )
    synth = rows[rows["set"] == "synthetic_val"]
    logits = fake_logits(None, list(synth["text"]), None)
    distil, _ = testrun.score_distilbert(synth, logits, testrun.frozen.temperature_t, 42)
    distil.to_csv(results / "distilbert_varied_predictions_val_scaled.csv", index=False)
    args = ["rehearse", "--model-root", str(models), "--results-dir", str(results)]
    return results, args


def test_rehearse_passes_and_writes_nothing(rehearsal):
    results, args = rehearsal
    before = {p.name: p.read_bytes() for p in results.iterdir()}
    assert script.main(args) == 0
    assert {p.name: p.read_bytes() for p in results.iterdir()} == before


@pytest.mark.parametrize(
    "name, column, value",
    [
        ("distilbert_varied_predictions_val_scaled.csv", "confidence", 0.5),
        ("distilbert_varied_predictions_val_scaled.csv", "predicted", "human_agent"),
        ("baseline_varied_predictions_val.csv", "predicted", "human_agent"),
    ],
)
def test_rehearse_fails_on_mismatch(rehearsal, name, column, value):
    results, args = rehearsal
    frame = pd.read_csv(results / name, keep_default_na=False)
    frame.loc[0, column] = value
    frame.to_csv(results / name, index=False)
    assert script.main(args) == 1


# --- the LLM run ---

ROUTER = script.router
IN_LIST_TEXT = "purple kettle"
KEY = "made-up-key"


class Opener:
    """One outcome per request: a dict is a 200 body, an exception is raised."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.sent = []

    def __call__(self, request, timeout):
        self.sent.append(json.loads(request.data)["messages"][1]["content"])
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return io.BytesIO(json.dumps(outcome).encode())


def reply(intent="invoices", usage=True) -> dict:
    body = {
        "model": "served-model",
        "provider": "some-provider",
        "choices": [{"message": {"content": json.dumps({"intent": intent})}}],
    }
    if usage:
        body["usage"] = {
            "cost": 0.001,
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
        }
    return body


def server_error():
    return urllib.error.HTTPError(ROUTER.URL, 500, "nope", {}, io.BytesIO(b"{}"))


@pytest.fixture
def llm_dirs(dirs, tmp_path, monkeypatch):
    """Two in-list rows (0 and 2) around one off-list row."""
    processed = dirs[0]
    content = (
        "text,intent,off_list_kind\npurple kettle,invoices,\n"
        "giraffe lecture,,unrelated\nmarmalade jar,check_menu,\n"
    )
    (processed / "synthetic_test.csv").write_text(content)
    monkeypatch.setattr(
        testrun,
        "frozen",
        dataclasses.replace(testrun.frozen, test_file_sha_synthetic=sha(content.encode())),
    )
    monkeypatch.setattr(testrun, "EXPECTED_ROWS", testrun.EXPECTED_ROWS | {"synthetic_test": 3})
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    return processed, tmp_path / "out"


def llm(llm_dirs, opener) -> int:
    processed, out = llm_dirs
    args = ["llm", "--processed-dir", str(processed), "--out-dir", str(out)]
    return script.main(args, opener=opener, sleep=lambda seconds: None)


def llm_csv(llm_dirs) -> pd.DataFrame:
    path = llm_dirs[1] / "predictions_llm_test.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_recording_opener_counts_retries_and_tokens():
    recorder = testrun.recording_opener(Opener(server_error(), reply()))
    result = ROUTER.call("purple kettle", KEY, opener=recorder, sleep=lambda seconds: None)
    assert result["predicted"] == "invoices"
    assert result["cost_usd"] == 0.001
    assert recorder.tries == 2
    assert recorder.usage["total_tokens"] == 12


def test_llm_sends_only_in_list_text(llm_dirs, capsys):
    opener = Opener(reply(), reply("check_in"))
    assert llm(llm_dirs, opener) == 0
    assert opener.sent == [IN_LIST_TEXT, "marmalade jar"]
    frame = llm_csv(llm_dirs)
    assert list(frame.columns) == [
        "text",
        "gold",
        "predicted",
        "confidence",
        "set",
        "cost_usd",
        "response_seconds",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "tries",
    ]
    assert list(frame["gold"]) == ["invoices", "check_menu"]
    assert list(frame["predicted"]) == ["invoices", "check_in"]
    assert list(frame["confidence"]) == ["", ""]
    assert list(frame["set"]) == ["synthetic_test"] * 2
    assert list(frame["input_tokens"]) == ["10", "10"]
    assert list(frame["tries"]) == ["1", "1"]
    meta = json.loads((llm_dirs[1] / "m4_llm_test_meta.json").read_text())
    assert meta["off_list_rows_not_sent"] == 1
    assert meta["invalid_rows"] == []
    assert meta["served_models"] == ["served-model"]
    assert meta["providers"] == ["some-provider"]
    assert meta["prompt"] == testrun.frozen.llm_prompt
    printed = capsys.readouterr()
    assert not any(m in printed.out + printed.err for m in MESSAGES)


def test_llm_resumes_from_journal(llm_dirs, capsys):
    refused = urllib.error.HTTPError(ROUTER.URL, 401, "nope", {}, io.BytesIO(b"{}"))
    assert llm(llm_dirs, Opener(reply("not_an_intent"), refused)) == 1
    assert not (llm_dirs[1] / "predictions_llm_test.csv").exists()
    printed = capsys.readouterr().out
    assert "HTTP 401" in printed and "1 answer(s)" in printed
    assert not any(m in printed for m in MESSAGES)

    second = Opener(reply())
    assert llm(llm_dirs, second) == 0
    assert second.sent == ["marmalade jar"]
    assert list(llm_csv(llm_dirs)["predicted"]) == ["", "invoices"]
    meta = json.loads((llm_dirs[1] / "m4_llm_test_meta.json").read_text())
    assert meta["invalid_rows"] == [0]
    assert llm(llm_dirs, Opener()) == 1  # the CSV exists: no second run


@pytest.mark.parametrize("torn", ['{"row": 2, "predi', '{"row": 2, "predicted": "check_menu"'])
def test_llm_recalls_the_row_of_a_torn_last_line(llm_dirs, torn):
    refused = urllib.error.HTTPError(ROUTER.URL, 401, "nope", {}, io.BytesIO(b"{}"))
    assert llm(llm_dirs, Opener(reply(), refused)) == 1
    journal = llm_dirs[1] / "m4_llm_journal.jsonl"
    with journal.open("a") as file:
        file.write(torn)  # killed mid-append: no newline

    second = Opener(reply())
    assert llm(llm_dirs, second) == 0
    assert second.sent == ["marmalade jar"]
    assert [json.loads(line)["row"] for line in journal.read_text().splitlines()] == [0, 2]


@pytest.mark.parametrize("journal_text", ['{"row": 0, "predi\n', 'torn\n{"row": 0}'])
def test_llm_refuses_a_bad_line_that_is_not_torn(llm_dirs, journal_text):
    llm_dirs[1].mkdir(parents=True)
    journal = llm_dirs[1] / "m4_llm_journal.jsonl"
    journal.write_text(journal_text)
    opener = Opener()
    assert llm(llm_dirs, opener) == 1
    assert opener.sent == []
    assert journal.read_text() == journal_text


def test_llm_refuses_changed_prompt(llm_dirs, monkeypatch):
    monkeypatch.setattr(ROUTER, "PROMPT", "another prompt")
    opener = Opener()
    assert llm(llm_dirs, opener) == 1
    assert opener.sent == []
    assert not llm_dirs[1].exists()


def test_llm_refuses_changed_test_file(llm_dirs):
    path = llm_dirs[0] / "synthetic_test.csv"
    path.write_bytes(path.read_bytes() + b" ")
    opener = Opener()
    assert llm(llm_dirs, opener) == 1
    assert opener.sent == []


def test_llm_needs_a_key(llm_dirs, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    opener = Opener()
    assert llm(llm_dirs, opener) == 1
    assert opener.sent == []


def test_llm_missing_usage_stays_empty(llm_dirs):
    assert llm(llm_dirs, Opener(reply(usage=False), reply(usage=False))) == 0
    frame = llm_csv(llm_dirs)
    for column in ("cost_usd", "input_tokens", "output_tokens", "total_tokens"):
        assert list(frame[column]) == ["", ""]
