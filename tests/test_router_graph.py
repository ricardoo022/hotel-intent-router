"""M7 B3 unit 3: the LangGraph app, its three modes and its failure table.

Real saved validation answers (`SavedModel`, `SavedLlm`), the real Docker service on
127.0.0.1, and real failures without a paid call. No stub clients.
"""

import json
import socket
import urllib.request
from functools import cache
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.labels import INTENTS
from hotel_router.llm_backup import load_answers, message_id
from hotel_router.router_actions import ACTIONS, NONE_ANSWER, RECEPTION
from hotel_router.router_clients import (
    HttpModelClient,
    LlmOutcome,
    OpenRouterLlm,
)
from hotel_router.router_graph import (
    HYBRID_CUTOFF,
    MODES,
    RECORD_FIELDS,
    Router,
    RouterSettings,
    _cost,
)
from hotel_router.router_replay import SavedLlm, SavedModel, load_saved_model

ROOT = Path(__file__).resolve().parent.parent
MODEL_CSV = ROOT / "results/distilbert_varied_predictions_val_scaled.csv"
E1_CSV = ROOT / "results/m7_llm_backup_val.csv"
CUTOFF = HYBRID_CUTOFF


def proxy_opener():
    proxy = urllib.request.ProxyHandler({"https": "http://127.0.0.1:1"})
    return urllib.request.build_opener(proxy).open


def closed_url() -> str:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _first(frame, **conditions):
    selected = frame
    for column, value in conditions.items():
        selected = selected[selected[column] == value]
    assert len(selected) > 0, f"no real saved row for {conditions}"
    return selected.iloc[0]


@cache
def saved_rows():
    model = load_saved_model(MODEL_CSV)
    answers = load_answers(E1_CSV)
    text_by_id = {message_id(t): t for t in model["text"]}
    llm = pd.DataFrame(
        {
            "text": [text_by_id[i] for i in answers["id"]],
            "predicted": answers["predicted"],
            "cost_usd": answers["cost_usd"],
            "tries": answers["tries"],
            "tries_without_cost": answers["tries_without_cost"],
        }
    )
    return model, llm


def router(mode, model=None, llm=None, **kw):
    settings = RouterSettings(mode=mode, cutoff=kw.pop("cutoff", CUTOFF), **kw)
    return Router(settings, model_client=model, llm_client=llm)


# --- every intent reaches its own action, in every mode ---


def test_model_only_every_intent_reaches_its_action():
    model, llm = saved_rows()
    for intent in INTENTS:
        row = _first(model, predicted=intent)
        app = router("model_only", SavedModel(model))
        record = app.route(row["text"])
        assert (record["ended_at"], record["path"]) == (intent, ["ask_model", "act"])
        assert record["action"] == ACTIONS[intent]
        assert record["llm_tries"] == 0 and record["llm_cost_usd"] == 0.0
        assert record["llm_answer"] is None and record["llm_status"] is None


def test_llm_only_every_intent_reaches_its_action():
    model, llm = saved_rows()
    for intent in INTENTS:
        row = _first(llm, predicted=intent)
        app = router("llm_only", llm=SavedLlm(llm))
        record = app.route(row["text"])
        assert (record["ended_at"], record["path"]) == (
            intent,
            ["check_input", "ask_llm", "act"],
        )
        assert record["action"] == ACTIONS[intent]
        assert record["llm_answer"] == intent


def test_hybrid_confident_model_keeps_every_intent_with_real_saved_rows():
    model, llm = saved_rows()
    for intent in INTENTS:
        row = _first(model[model["confidence"] >= CUTOFF], predicted=intent)
        app = router("hybrid", SavedModel(model), SavedLlm(llm))
        record = app.route(row["text"])
        assert (record["ended_at"], record["path"]) == (intent, ["ask_model", "act"])
        assert record["model_intent"] == intent


def test_hybrid_unsure_model_hands_over_to_the_real_saved_llm_answer():
    model, llm = saved_rows()
    candidates = model[
        (model["confidence"] < CUTOFF) & model["predicted"].ne("") & model["gold"].ne("")
    ]
    row = _first(candidates)
    answer = llm.loc[llm["text"] == row["text"], "predicted"].iloc[0]
    assert answer in INTENTS
    app = router("hybrid", SavedModel(model), SavedLlm(llm))
    record = app.route(row["text"])
    assert (record["ended_at"], record["path"]) == (
        answer,
        ["ask_model", "ask_llm", "act"],
    )
    assert record["model_intent"] == row["predicted"]
    assert record["llm_answer"] == answer


@pytest.mark.parametrize("mode", ["llm_only", "hybrid"])
def test_none_of_these_goes_to_reception(mode):
    model, llm = saved_rows()
    candidates = llm[llm["predicted"] == NONE_ANSWER]
    if mode == "hybrid":
        low = set(model.loc[model["confidence"] < CUTOFF, "text"])
        candidates = candidates[candidates["text"].isin(low)]
    row = _first(candidates)
    app = router(mode, SavedModel(model) if mode == "hybrid" else None, SavedLlm(llm))
    record = app.route(row["text"])
    assert record["ended_at"] == RECEPTION
    assert record["reception_reason"] == "llm_none_of_these"
    assert record["path"][-1] == "reception"


# --- the cut-off and the threshold ---


def test_hybrid_confidence_exactly_at_a_real_cutoff_stays_with_the_model():
    model, llm = saved_rows()
    row = _first(model[model["gold"].ne("")])
    cutoff = float(row["confidence"])
    app = router("hybrid", SavedModel(model), SavedLlm(llm), cutoff=cutoff)
    record = app.route(row["text"])
    assert record["path"] == ["ask_model", "act"]
    assert record["ended_at"] == row["predicted"]


def test_hybrid_just_below_a_real_confidence_goes_to_the_saved_llm_answer():
    model, llm = saved_rows()
    in_list_answers = set(llm.loc[llm["predicted"].isin(INTENTS), "text"])
    candidates = model[model["gold"].ne("") & model["text"].isin(in_list_answers)]
    row = _first(candidates)
    answer = llm.loc[llm["text"] == row["text"], "predicted"].iloc[0]
    assert answer in INTENTS
    app = router("hybrid", SavedModel(model), SavedLlm(llm), cutoff=float(row["confidence"]) + 1e-9)
    record = app.route(row["text"])
    assert record["path"] == ["ask_model", "ask_llm", "act"]
    assert record["ended_at"] == answer


def test_model_only_threshold_at_a_real_value_keeps_the_action_and_below_goes_to_reception():
    model = saved_rows()[0]
    row = _first(model)
    confidence = float(row["confidence"])
    at = router("model_only", SavedModel(model), threshold=confidence).route(row["text"])
    below = router("model_only", SavedModel(model), threshold=confidence + 1e-9).route(row["text"])
    assert at["ended_at"] == row["predicted"]
    assert (below["ended_at"], below["reception_reason"]) == (RECEPTION, "below_threshold")
    assert (below["model_intent"], below["model_confidence"]) == (
        row["predicted"],
        confidence,
    )


def test_model_only_without_a_threshold_never_sends_to_reception_for_low_confidence():
    model = saved_rows()[0]
    row = model.loc[model["confidence"].idxmin()]
    record = router("model_only", SavedModel(model)).route(row["text"])
    assert record["ended_at"] == row["predicted"]


# --- the failure table on real services and saved answers ---


def test_model_only_real_service_400_goes_to_reception(real_service_url):
    app = router("model_only", HttpModelClient(real_service_url))
    for text in ("", "x" * 10_001):
        record = app.route(text)
        assert (record["ended_at"], record["reception_reason"]) == (RECEPTION, "invalid_input")


def test_model_only_service_down_goes_to_reception():
    record = router("model_only", HttpModelClient(closed_url())).route("hi")
    assert (record["ended_at"], record["reception_reason"]) == (RECEPTION, "service_unavailable")


def test_llm_only_bad_message_goes_to_reception_without_a_paid_call():
    llm = saved_rows()[1]
    for text in ("", "   \n", "x" * 10_001):
        record = router("llm_only", None, SavedLlm(llm)).route(text)
        assert (record["ended_at"], record["reception_reason"]) == (RECEPTION, "invalid_input")
        assert record["path"] == ["check_input", "reception"]


@pytest.mark.parametrize("text", ["", "x" * 10_001])
def test_hybrid_real_service_400_goes_to_reception_without_a_paid_call(real_service_url, text):
    llm = saved_rows()[1]
    record = router("hybrid", HttpModelClient(real_service_url), SavedLlm(llm)).route(text)
    assert (record["ended_at"], record["reception_reason"]) == (RECEPTION, "invalid_input")
    assert "ask_llm" not in record["path"]


def test_hybrid_service_down_asks_the_saved_llm_after_the_apps_own_check():
    llm = saved_rows()[1]
    row = _first(llm[llm["predicted"].isin(INTENTS)])
    record = router("hybrid", HttpModelClient(closed_url()), SavedLlm(llm)).route(row["text"])
    assert record["path"] == ["ask_model", "check_input", "ask_llm", "act"]
    assert record["ended_at"] == row["predicted"]
    assert record["model_intent"] is None


@pytest.mark.parametrize("text", ["", "x" * 10_001])
def test_hybrid_service_down_and_bad_message_goes_to_reception_without_a_paid_call(text):
    llm = saved_rows()[1]
    record = router("hybrid", HttpModelClient(closed_url()), SavedLlm(llm)).route(text)
    assert (record["ended_at"], record["reception_reason"]) == (RECEPTION, "invalid_input")
    assert "ask_llm" not in record["path"]


def test_llm_failure_goes_to_reception_without_a_paid_call():
    client = OpenRouterLlm("not-a-key", max_tries=1, opener=proxy_opener())
    record = router("llm_only", None, client).route("hi")
    assert (record["ended_at"], record["reception_reason"]) == (RECEPTION, "llm_failed")
    assert record["llm_status"] == "failed"
    assert record["llm_tries"] == 1 and record["llm_cost_usd"] is None
    assert record["llm_tries_without_cost"] == 1


def test_llm_only_call_limit_goes_to_reception_without_a_paid_call():
    llm = saved_rows()[1]
    row = _first(llm[llm["tries"] == 2])
    app = router("llm_only", None, SavedLlm(llm), max_llm_tries=2)
    first_record = app.route(row["text"])
    second = app.route(row["text"])
    assert first_record["ended_at"] == row["predicted"]
    assert (second["ended_at"], second["reception_reason"]) == (RECEPTION, "llm_call_limit")
    assert second["llm_status"] == "limit"


def test_hybrid_call_limit_only_stops_the_messages_that_need_the_llm():
    model, llm = saved_rows()
    low = model[
        (model["confidence"] < CUTOFF)
        & model["gold"].ne("")
        & model["text"].isin(set(llm.loc[llm["tries"] == 1, "text"]))
    ]
    assert len(low) >= 2, "need two real low-confidence single-try LLM rows"
    first_row, second_row = low.iloc[0], low.iloc[1]
    high = _first(model[model["confidence"] >= CUTOFF])
    app = router("hybrid", SavedModel(model), SavedLlm(llm), max_llm_tries=1)
    first_record = app.route(first_row["text"])
    assert first_record["path"] == ["ask_model", "ask_llm", "act"]
    limited = app.route(second_row["text"])
    assert (limited["ended_at"], limited["reception_reason"]) == (RECEPTION, "llm_call_limit")
    confident = app.route(high["text"])
    assert confident["path"] == ["ask_model", "act"]


def test_the_app_adds_up_every_saved_try_retries_included():
    llm = saved_rows()[1]
    row = _first(llm[llm["tries"] >= 2])
    other = llm[llm["text"] != row["text"]].iloc[0]
    app = router("llm_only", None, SavedLlm(llm))
    app.route(row["text"])
    assert app.llm_tries_used == int(row["tries"])
    used = app.llm_tries_used
    app.route(other["text"])
    assert app.llm_tries_used == used + int(other["tries"])


# --- the result record ---


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_fills_the_same_record(mode):
    model, llm = saved_rows()
    row = _first(llm[llm["predicted"].isin(INTENTS)])
    record = router(mode, SavedModel(model), SavedLlm(llm)).route(row["text"])
    assert list(record) == list(RECORD_FIELDS)
    assert record["mode"] == mode
    assert record["seconds"] >= 0


def test_the_record_holds_real_saved_cost_and_tries():
    llm = saved_rows()[1]
    candidates = llm[(llm["tries"] >= 2) & llm["cost_usd"].notna()]
    row = _first(candidates)
    record = router("llm_only", None, SavedLlm(llm)).route(row["text"])
    assert (record["llm_tries"], record["llm_cost_usd"], record["llm_tries_without_cost"]) == (
        int(row["tries"]),
        float(row["cost_usd"]),
        int(row["tries_without_cost"]),
    )
    assert record["llm_status"] == "ok"


def test_cost_helper_keeps_reported_cost_and_none_when_every_try_is_missing():
    failed = LlmOutcome("failed", None, 3, 0.0004, 1, "x")
    missing = LlmOutcome("ok", "check_out", 2, 0.0, 2)
    assert _cost(failed) == 0.0004
    assert _cost(missing) is None
    assert _cost(None) == 0.0


def test_no_llm_question_means_no_llm_fields():
    model = saved_rows()[0]
    row = _first(model)
    record = router("model_only", SavedModel(model)).route(row["text"])
    assert (record["llm_tries"], record["llm_cost_usd"], record["llm_answer"]) == (0, 0.0, None)
    assert record["llm_status"] is None


def test_the_record_names_the_cutoff_threshold_and_prompt_version():
    model, llm = saved_rows()
    row = _first(model)
    record = router("hybrid", SavedModel(model), SavedLlm(llm), threshold=None).route(row["text"])
    assert (record["cutoff"], record["prompt_version"]) == (CUTOFF, "v1")
    assert record["threshold"] is None


def test_missing_saved_lookup_never_crashes_a_message():
    model, llm = saved_rows()
    missing = "a message that is not in the saved validation set"
    model_record = router("model_only", SavedModel(model)).route(missing)
    assert (model_record["ended_at"], model_record["reception_reason"]) == (
        RECEPTION,
        "service_unavailable",
    )
    llm_record = router("llm_only", None, SavedLlm(llm)).route(missing)
    assert (llm_record["ended_at"], llm_record["reception_reason"]) == (RECEPTION, "llm_failed")


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="mode"):
        RouterSettings(mode="both")


def test_a_mode_needs_its_clients():
    with pytest.raises(ValueError, match="model"):
        Router(RouterSettings(mode="hybrid"), llm_client=OpenRouterLlm("no-key"))
    with pytest.raises(ValueError, match="LLM"):
        Router(RouterSettings(mode="llm_only"))


def test_when_the_limit_is_used_up_the_client_is_not_asked_at_all():
    llm = saved_rows()[1]
    row = _first(llm[llm["tries"] == 2])
    app = router("llm_only", None, SavedLlm(llm), max_llm_tries=2)
    app.route(row["text"])
    limited = app.route(row["text"])
    assert (limited["reception_reason"], limited["llm_status"]) == ("llm_call_limit", "limit")


@pytest.mark.parametrize("threshold", [float("nan"), -0.1, 1.5])
def test_a_threshold_outside_zero_to_one_is_refused(threshold):
    with pytest.raises(ValueError, match="threshold"):
        RouterSettings(mode="model_only", threshold=threshold)


@pytest.mark.parametrize("cutoff", [float("nan"), -0.1, 1.5])
def test_a_cutoff_outside_zero_to_one_is_refused(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        RouterSettings(mode="hybrid", cutoff=cutoff)


@pytest.mark.parametrize("tries", [-1, True])
def test_a_negative_or_boolean_try_limit_is_refused(tries):
    with pytest.raises(ValueError, match="max_llm_tries"):
        RouterSettings(mode="llm_only", max_llm_tries=tries)


def test_the_default_cutoff_is_the_one_x1_chose():
    model, llm = saved_rows()
    chosen = json.loads((ROOT / "results/m7_cutoff.json").read_text())["chosen"]
    settings = RouterSettings(mode="hybrid")
    assert settings.cutoff == chosen
    row = _first(model)
    record = Router(settings, SavedModel(model), SavedLlm(llm)).route(row["text"])
    assert record["cutoff"] == chosen
