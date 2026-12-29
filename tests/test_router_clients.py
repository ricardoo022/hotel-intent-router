"""M7 B3 unit 2: the service client and the OpenRouter client.

Real Docker service on 127.0.0.1, real saved validation answers, real closed-port failures,
and pure small-input tests for the parsing helpers. No paid LLM call.
"""

import json
import socket
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.labels import INTENTS
from hotel_router.router_actions import NONE_ANSWER, load_prompt
from hotel_router.router_clients import (
    HttpModelClient,
    ModelBadRequest,
    ModelUnavailable,
    OpenRouterLlm,
    _parse,
    _parse_model_answer,
    _reported_cost,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_CSV = ROOT / "results/distilbert_varied_predictions_val_scaled.csv"


def proxy_opener():
    """A real urllib opener that sends through a closed 127.0.0.1 port."""
    proxy = urllib.request.ProxyHandler({"https": "http://127.0.0.1:1"})
    return urllib.request.build_opener(proxy).open


def closed_url() -> str:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    return f"http://127.0.0.1:{port}"


# --- the M5 service ---


def test_client_matches_the_real_service_on_a_saved_val_message(real_service_url):
    saved = pd.read_csv(MODEL_CSV, keep_default_na=False).iloc[0]
    client = HttpModelClient(real_service_url)
    intent, confidence = client.predict(saved["text"])
    assert intent == saved["predicted"]
    assert abs(confidence - float(saved["confidence"])) <= 0.001


@pytest.mark.parametrize("text", ["", "   ", "a" * 10_001])
def test_service_rejects_empty_whitespace_and_oversized_as_bad_request(real_service_url, text):
    client = HttpModelClient(real_service_url)
    with pytest.raises(ModelBadRequest):
        client.predict(text)


def test_client_against_a_closed_port_is_unavailable():
    client = HttpModelClient(closed_url())
    with pytest.raises(ModelUnavailable):
        client.predict("hello")


def test_client_with_a_too_short_timeout_is_unavailable(real_service_url):
    saved = pd.read_csv(MODEL_CSV, keep_default_na=False).iloc[0]
    client = HttpModelClient(real_service_url, timeout=1e-9)
    with pytest.raises(ModelUnavailable):
        client.predict(saved["text"])


def test_model_answer_parser_accepts_a_valid_intent_and_confidence():
    assert _parse_model_answer({"intent": "check_in", "confidence": 0.93}) == ("check_in", 0.93)


@pytest.mark.parametrize(
    "body",
    [
        {"intent": "check_in", "confidence": True},
        {"intent": "check_in", "confidence": "0.9"},
        {"intent": "check_in", "confidence": float("nan")},
        {"intent": "check_in", "confidence": float("inf")},
        {"intent": "check_in", "confidence": -0.1},
        {"intent": "check_in", "confidence": 1.5},
        {"intent": "check_in"},
        {"intent": "not_an_intent", "confidence": 0.9},
    ],
)
def test_model_answer_parser_rejects_bad_values(body):
    with pytest.raises(ModelUnavailable):
        _parse_model_answer(body)


# --- the OpenRouter client ---


def test_request_uses_the_versioned_prompt_model_enum_and_token_cap():
    client = OpenRouterLlm("sk-test-key")
    request = client._request("late check-in?")
    body = json.loads(request.data)
    assert request.get_header("Authorization") == "Bearer sk-test-key"
    assert body["model"] == "google/gemini-3.8-flash"
    assert body["temperature"] == 0
    assert body["max_tokens"] == 2048
    assert body["messages"][0] == {"role": "system", "content": load_prompt()}
    assert body["messages"][1] == {"role": "user", "content": "late check-in?"}
    enum = body["response_format"]["json_schema"]["schema"]["properties"]["intent"]["enum"]
    assert set(enum) == {*INTENTS, NONE_ANSWER}


@pytest.mark.parametrize(
    ("content", "answer"),
    [
        ('{"intent": "check_in"}', "check_in"),
        ('{"intent": "none_of_these"}', NONE_ANSWER),
        (None, None),
        ("", None),
        ("check_in", None),
        ('{"intent": "make_coffee"}', None),
        ('{"intent": "check_in", "why": "x"}', None),
    ],
)
def test_answer_parser_accepts_ok_and_none_and_rejects_outside_answers(content, answer):
    assert _parse(content) == answer


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, None),
        ("0.001", None),
        (float("nan"), None),
        (float("inf"), None),
        (-0.5, None),
        (0.0, 0.0),
        (0.000123, 0.000123),
    ],
)
def test_reported_cost_only_accepts_finite_non_negative_numbers(value, expected):
    assert _reported_cost(value) == expected


def test_a_real_connection_failure_is_failed_counted_and_hides_the_key():
    client = OpenRouterLlm("sk-test-secret", max_tries=1, opener=proxy_opener())
    outcome = client.ask("hello")
    assert (outcome.status, outcome.answer, outcome.tries, outcome.cost_usd) == (
        "failed",
        None,
        1,
        0.0,
    )
    assert outcome.tries_without_cost == 1
    shown = repr(outcome) + repr(client) + outcome.detail
    assert "sk-test-secret" not in shown


def test_a_real_connection_failure_is_retried_with_the_wait_and_counted():
    client = OpenRouterLlm("sk-test-secret", max_tries=2, opener=proxy_opener())
    outcome = client.ask("hello")
    assert (outcome.status, outcome.answer, outcome.tries, outcome.tries_without_cost) == (
        "failed",
        None,
        2,
        2,
    )


def test_the_call_limit_stops_retries_and_zero_allowed_makes_no_call():
    calls = []
    real_open = proxy_opener()

    def counting(request, timeout):
        calls.append(timeout)
        return real_open(request, timeout=timeout)

    client = OpenRouterLlm("sk-test-secret", max_tries=3, opener=counting)
    zero = client.ask("hello", tries_allowed=0)
    assert (zero.status, zero.tries) == ("limit", 0)
    assert calls == []
    one = client.ask("hello", tries_allowed=1)
    assert (one.status, one.tries) == ("limit", 1)
    assert len(calls) == 1


def test_a_limit_as_big_as_the_retries_ends_as_failed_not_limit():
    client = OpenRouterLlm("sk-test-secret", max_tries=1, opener=proxy_opener())
    outcome = client.ask("hello", tries_allowed=1)
    assert (outcome.status, outcome.tries) == ("failed", 1)
