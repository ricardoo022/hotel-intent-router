"""M7 B3 unit 5: the demo command `scripts/20_route_message.py`.

Real Docker service on 127.0.0.1, real saved E1 answers, real closed-port failure; no paid call.
"""

import importlib.util
import socket
from functools import cache
from pathlib import Path

import pytest

from hotel_router.router_clients import HttpModelClient
from hotel_router.router_replay import load_e1, load_saved_model

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("route_message", ROOT / "scripts/20_route_message.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
MODEL_CSV = ROOT / "results/distilbert_varied_predictions_val_scaled.csv"
E1_CSV = ROOT / "results/m7_llm_backup_val.csv"


@cache
def saved_rows():
    model = load_saved_model(MODEL_CSV)
    e1 = load_e1(E1_CSV, model)
    return model, e1


def closed_url() -> str:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def first(frame, **conditions):
    selected = frame
    for column, value in conditions.items():
        selected = selected[selected[column] == value]
    assert len(selected) > 0, f"no real saved row for {conditions}"
    return selected.iloc[0]


def run(argv, capsys):
    code = cli.main(argv)
    return code, capsys.readouterr().out


def test_all_modes_side_by_side_on_a_real_saved_message_without_a_paid_call(
    real_service_url, monkeypatch, capsys
):
    e1 = saved_rows()[1]
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    message = e1.iloc[0]["text"]
    code, out = run([message, "--mode", "all", "--service-url", real_service_url], capsys)
    assert code == 0
    for mode in ("model_only", "llm_only", "hybrid"):
        assert mode in out
    assert "SAVED LLM" in out and "E1" in out
    assert "hybrid cut-off 0.9 (frozen by M7 X1)" in out
    assert "provisional" not in out
    for column in ("ended at", "path", "confidence", "LLM cost", "time"):
        assert column in out
    assert "fake" not in out.lower() and "pretend" not in out
    leaks = message in out
    assert not leaks


def test_one_mode_prints_path_confidence_cost_and_time(real_service_url, capsys):
    model, e1 = saved_rows()
    in_list = e1[e1["gold"].ne("")]
    low = set(model.loc[model["confidence"] < 0.90, "text"])
    row = first(in_list[in_list["text"].isin(low)])
    _intent, confidence = HttpModelClient(real_service_url).predict(row["text"])
    code, out = run(
        [row["text"], "--mode", "hybrid", "--service-url", real_service_url],
        capsys,
    )
    assert code == 0
    assert row["predicted"] in out
    assert "ask_model -> ask_llm -> act" in out
    assert f"{confidence:.4f}" in out
    assert f"${float(row['cost_usd']):.6f}" in out
    assert "(pretend)" not in out


def test_model_only_needs_no_llm_flag(real_service_url, capsys):
    model = saved_rows()[0]
    row = first(model)
    code, out = run(
        [row["text"], "--mode", "model_only", "--service-url", real_service_url], capsys
    )
    assert code == 0
    assert row["predicted"] in out
    assert "SAVED LLM" not in out and "OPENROUTER" not in out


def test_an_llm_mode_without_live_flag_on_an_unsaved_message_makes_no_call_and_says_why(capsys):
    code, out = run(["we need a taxi", "--mode", "llm_only"], capsys)
    assert code == 2
    assert "live LLM" in out and "--live-llm" in out
    assert "fake" not in out.lower()


def test_live_llm_without_a_key_makes_no_call(capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    code, out = run(["hi", "--mode", "llm_only", "--live-llm"], capsys)
    assert code == 1
    assert "OPENROUTER_API_KEY" in out


def test_missing_saved_answers_report_the_file_error_and_make_no_call(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    args = cli.argparse.Namespace(live_llm=False)
    client, message = cli.build_llm(args, {}, "a message")
    assert client is None and message[1] == 1
    assert "Saved E1 answers could not be read" in message[0] and "No call was made" in message[0]


def test_the_key_is_never_printed(capsys, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-value with space")
    code, out = run(["hi", "--mode", "llm_only", "--live-llm"], capsys)
    assert code == 1  # whitespace in the key: refused before any call
    assert "sk-secret" not in out


def test_service_down_shows_reception_in_model_only(capsys):
    code, out = run(["hi", "--mode", "model_only", "--service-url", closed_url()], capsys)
    assert code == 0
    assert "reception" in out and "service_unavailable" in out


def test_cutoff_and_threshold_are_settings(real_service_url, capsys):
    model, e1 = saved_rows()
    confident = first(model[model["confidence"] >= 0.90])
    code, out = run(
        [
            confident["text"],
            "--mode",
            "hybrid",
            "--cutoff",
            "0.30",
            "--service-url",
            real_service_url,
        ],
        capsys,
    )
    assert code == 0
    assert "hybrid cut-off 0.3 (set by hand, not X1's)" in out
    assert "ask_model -> act" in out  # real confidence >= 0.30 stays with the model
    low = model.loc[model["confidence"].idxmin()]
    code, out = run(
        [
            low["text"],
            "--mode",
            "model_only",
            "--threshold",
            "0.5",
            "--service-url",
            real_service_url,
        ],
        capsys,
    )
    assert code == 0 and "below_threshold" in out


def test_unknown_mode_is_refused():
    with pytest.raises(SystemExit):
        cli.main(["hi", "--mode", "both"])


def test_the_removed_pretend_flag_is_refused():
    with pytest.raises(SystemExit) as stop:
        cli.main(["hi", "--mode", "llm_only", "--fake-llm"])
    assert stop.value.code == 2


def test_an_unknown_cost_prints_as_missing_not_zero():
    row = cli.row(
        {
            "mode": "llm_only",
            "ended_at": "reception",
            "path": ["check_input", "ask_llm", "reception"],
            "model_confidence": None,
            "llm_cost_usd": None,
            "seconds": 0.01,
        }
    )
    assert row[4] == "missing"


def test_the_live_banner_names_the_model_the_client_really_uses_and_hides_the_key():
    args = cli.argparse.Namespace(live_llm=True)
    client, banner = cli.build_llm(args, {"OPENROUTER_API_KEY": "sk-secret"}, "hi")
    assert "google/gemini-3.8-flash" in banner and "paid" in banner
    assert "sk-secret" not in banner and not hasattr(client, "calls")  # no call was made
