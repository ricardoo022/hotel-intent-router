"""The two outside calls of the M7 router: the M5 service and the LLM (M7 B3).

The LLM transport (HTTP, JSON parsing, which errors are worth a retry) is the one already
used in scripts/07_llm_router.py (M3 E1); it is loaded from there so there is one copy.
"""

import http.client
import importlib.util
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from hotel_router.labels import INTENTS
from hotel_router.router_actions import NONE_ANSWER, ROOT, load_prompt

# --- the M5 service ---


class ModelBadRequest(Exception):
    """The service answered 400: the message is empty or too long."""


class ModelUnavailable(Exception):
    """The service is down, too slow, or answered something unusable."""


def _parse_model_answer(body) -> tuple[str, float]:
    """Validate one /predict JSON body; anything unusable is ModelUnavailable."""
    try:
        intent, confidence = body["intent"], body["confidence"]
        if isinstance(confidence, bool) or not isinstance(confidence, int | float):
            raise ValueError
        if not 0.0 <= confidence <= 1.0:  # also false for NaN
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ModelUnavailable("unusable answer") from None
    if intent not in INTENTS:
        raise ModelUnavailable("unknown intent")
    return intent, float(confidence)


class HttpModelClient:
    """POST /predict on the Docker service. One try: the hybrid has the LLM as its backup."""

    def __init__(self, base_url: str, timeout: float = 5.0, opener=urllib.request.urlopen):
        self.url = base_url.rstrip("/") + "/predict"
        self.timeout = timeout
        self.opener = opener

    def predict(self, text: str) -> tuple[str, float]:
        request = urllib.request.Request(
            self.url,
            data=json.dumps({"message": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener(request, timeout=self.timeout) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code in (400, 422):  # 422: the body was not a string message
                raise ModelBadRequest from None
            raise ModelUnavailable(f"HTTP {error.code}") from None
        except (
            OSError,
            ValueError,
            http.client.HTTPException,
        ) as error:  # refused, cut off, not JSON
            raise ModelUnavailable(type(error).__name__) from None
        return _parse_model_answer(body)


# E1's dearest answer used about 540 output tokens; a cut-off answer does not parse,
# so it counts as invalid and goes to reception.
MAX_OUTPUT_TOKENS = 2048

# --- the LLM ---


@dataclass(frozen=True)
class LlmOutcome:
    """What one LLM question produced.

    status: ok (answer is an intent or NONE_ANSWER), invalid (answer outside the list),
    failed (retries ran out or a non-retryable error), limit (the call limit stopped it).
    cost_usd sums the costs the provider reported; tries_without_cost counts the tries that
    reported none (missing, not zero).
    """

    status: Literal["ok", "invalid", "failed", "limit"]
    answer: str | None
    tries: int
    cost_usd: float
    tries_without_cost: int
    detail: str = ""


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal[(*INTENTS, NONE_ANSWER)]


@cache
def _m3():
    """scripts/07_llm_router.py, loaded as a module (its name starts with a digit)."""
    path = ROOT / "scripts" / "07_llm_router.py"
    spec = importlib.util.spec_from_file_location("llm_router_m3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse(content) -> str | None:
    if not isinstance(content, str):
        return None
    try:
        return Answer.model_validate_json(content).intent
    except ValidationError:
        return None


def _reported_cost(value) -> float | None:
    """The reported cost when it is a finite non-negative number (not a boolean), else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


class OpenRouterLlm:
    """google/gemini-3.8-flash through OpenRouter. Every try is counted, retries included."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 30.0,
        max_tries: int = 3,
        opener=urllib.request.urlopen,
        sleep=time.sleep,
        prompt: str | None = None,
    ):
        self._api_key = api_key
        self.timeout = timeout
        self.max_tries = max_tries
        self.opener = opener
        self.sleep = sleep
        self.prompt = load_prompt() if prompt is None else prompt

    def __repr__(self) -> str:  # never show the key
        return f"OpenRouterLlm(model={_m3().MODEL!r}, max_tries={self.max_tries})"

    def _request(self, text: str) -> urllib.request.Request:
        m3 = _m3()
        body = {
            "model": m3.MODEL,
            "temperature": m3.TEMPERATURE,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "messages": [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": text},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": Answer.model_json_schema(),
                },
            },
            "provider": {"require_parameters": True},
        }
        return urllib.request.Request(
            m3.URL,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

    def ask(self, text: str, tries_allowed: int | None = None) -> LlmOutcome:
        m3 = _m3()
        request = self._request(text)

        def opener(req, timeout):
            return self.opener(req, timeout=self.timeout)

        tries = missing = 0
        cost = 0.0
        detail = ""
        for attempt in range(1, self.max_tries + 1):
            if (
                tries_allowed is not None and tries >= tries_allowed
            ):  # stops the try after the last allowed one
                return LlmOutcome("limit", None, tries, cost, missing, "call limit")
            tries += 1
            try:
                got = m3._try_once(request, opener)
                reported = _reported_cost(got["cost_usd"])
            except m3.TechnicalError as error:
                missing += 1
                detail = str(error)
                if attempt < self.max_tries:
                    if tries_allowed is not None and tries >= tries_allowed:
                        return LlmOutcome("limit", None, tries, cost, missing, "call limit")
                    self.sleep(2**attempt)
                continue
            except Exception as error:  # not worth a retry; the try still went out and counts
                reason = str(error) if isinstance(error, RuntimeError) else type(error).__name__
                return LlmOutcome("failed", None, tries, cost, missing + 1, reason)
            if reported is None:
                missing += 1
            else:
                cost += reported
            answer = _parse(got["answer"])
            if answer is None:
                return LlmOutcome("invalid", None, tries, cost, missing, "invalid answer")
            return LlmOutcome("ok", answer, tries, cost, missing)
        return LlmOutcome("failed", None, tries, cost, missing, detail)
