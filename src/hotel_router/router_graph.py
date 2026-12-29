"""One LangGraph app with three modes: model only, LLM only, hybrid (M7 B3).

The message walks from step to step; the mode decides which arrow it takes.

    model_only   ask_model -> act                      (or reception)
    llm_only     check_input -> ask_llm -> act         (or reception)
    hybrid       ask_model -> act                      when confident
                 ask_model -> ask_llm -> act           when unsure (or check_input first
                                                       when the service is down)
"""

import operator
import time
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from hotel_router.router_actions import (
    ACTIONS,
    NONE_ANSWER,
    PROMPT_VERSION,
    RECEPTION,
    RECEPTION_ACTION,
)
from hotel_router.router_clients import LlmOutcome, ModelBadRequest
from hotel_router.validation import validate_message

MODES = ("model_only", "llm_only", "hybrid")

# X1 chose this on validation, frozen 2026-12-20, source results/m7_cutoff.json.
HYBRID_CUTOFF: float = 0.90

RECORD_FIELDS = (
    "mode",
    "ended_at",
    "action",
    "path",
    "reception_reason",
    "model_intent",
    "model_confidence",
    "llm_status",
    "llm_answer",
    "llm_tries",
    "llm_cost_usd",
    "llm_tries_without_cost",
    "seconds",
    "cutoff",
    "threshold",
    "prompt_version",
)


@dataclass(frozen=True)
class RouterSettings:
    mode: str
    cutoff: float = HYBRID_CUTOFF  # hybrid: confidence >= cutoff stays with the model
    threshold: float | None = None  # model only: confidence < threshold goes to reception
    max_llm_tries: int | None = None  # every try counts, retries included

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {self.mode!r}")
        if self.threshold is not None and not 0.0 <= self.threshold <= 1.0:  # false for NaN too
            raise ValueError(f"threshold must be between 0 and 1, not {self.threshold!r}")
        if not 0.0 <= self.cutoff <= 1.0:  # false for NaN too
            raise ValueError(f"cutoff must be between 0 and 1, not {self.cutoff!r}")
        tries = self.max_llm_tries
        if tries is not None and (isinstance(tries, bool) or tries < 0):
            raise ValueError(f"max_llm_tries must be 0 or more, not {tries!r}")


class State(TypedDict, total=False):
    message: str
    path: Annotated[list[str], operator.add]
    model_status: str  # ok | bad_request | unavailable
    model_intent: str
    model_confidence: float
    final_intent: str
    reason: str
    llm: LlmOutcome
    llm_status: str
    llm_answer: str
    ended_at: str
    action: str


def _cost(outcome: LlmOutcome | None) -> float | None:
    """0.0 when no try went out; None when tries went out and none reported a cost."""
    if outcome is None:
        return 0.0
    if outcome.tries and outcome.tries_without_cost >= outcome.tries:
        return None
    return outcome.cost_usd


class Router:
    def __init__(
        self, settings: RouterSettings, model_client=None, llm_client=None, clock=time.perf_counter
    ):
        if settings.mode in ("model_only", "hybrid") and model_client is None:
            raise ValueError(f"mode {settings.mode} needs a model client")
        if settings.mode in ("llm_only", "hybrid") and llm_client is None:
            raise ValueError(f"mode {settings.mode} needs an LLM client")
        self.settings = settings
        self.model_client = model_client
        self.llm_client = llm_client
        self.clock = clock
        self.llm_tries_used = 0
        self.graph = self._build()

    # --- steps ---

    def _ask_model(self, state: State) -> dict:
        update: dict = {"path": ["ask_model"]}
        try:
            intent, confidence = self.model_client.predict(state["message"])
        except ModelBadRequest:
            return {**update, "model_status": "bad_request", "reason": "invalid_input"}
        except Exception:  # ModelUnavailable, or any bug in a client: the message must not crash
            update["model_status"] = "unavailable"
            if self.settings.mode == "model_only":
                update["reason"] = "service_unavailable"
            return update
        update |= {"model_status": "ok", "model_intent": intent, "model_confidence": confidence}
        if self.settings.mode == "model_only":
            threshold = self.settings.threshold
            if threshold is not None and confidence < threshold:
                update["reason"] = "below_threshold"
            else:
                update["final_intent"] = intent
        elif confidence >= self.settings.cutoff:
            update["final_intent"] = intent
        return update

    def _check_input(self, state: State) -> dict:
        try:
            validate_message(state["message"])
        except ValueError:
            return {"path": ["check_input"], "reason": "invalid_input"}
        return {"path": ["check_input"]}

    def _ask_llm(self, state: State) -> dict:
        update: dict = {"path": ["ask_llm"]}
        limit = self.settings.max_llm_tries
        left = None if limit is None else limit - self.llm_tries_used
        if left is not None and left <= 0:
            return {**update, "llm_status": "limit", "reason": "llm_call_limit"}
        try:
            outcome = self.llm_client.ask(state["message"], left)
        except Exception:
            outcome = LlmOutcome("failed", None, 0, 0.0, 0, "client error")
        self.llm_tries_used += outcome.tries
        update |= {"llm": outcome, "llm_status": outcome.status}
        if outcome.status == "ok":
            update["llm_answer"] = outcome.answer
            if outcome.answer == NONE_ANSWER:
                update["reason"] = "llm_none_of_these"
            elif outcome.answer not in ACTIONS:  # a client that does not check its own answer
                update["reason"] = "llm_invalid_answer"
            else:
                update["final_intent"] = outcome.answer
        else:
            update["reason"] = {
                "invalid": "llm_invalid_answer",
                "failed": "llm_failed",
                "limit": "llm_call_limit",
            }[outcome.status]
        return update

    def _act(self, state: State) -> dict:
        intent = state["final_intent"]
        return {"path": ["act"], "ended_at": intent, "action": ACTIONS[intent]}

    def _reception(self, state: State) -> dict:
        return {"path": ["reception"], "ended_at": RECEPTION, "action": RECEPTION_ACTION}

    # --- arrows ---

    def _entry(self, state: State) -> str:
        return "check_input" if self.settings.mode == "llm_only" else "ask_model"

    @staticmethod
    def _after_model(state: State) -> str:
        if state.get("reason"):
            return "reception"
        if state["model_status"] == "unavailable":  # hybrid: the LLM covers for the service
            return "check_input"
        return "act" if state.get("final_intent") else "ask_llm"

    @staticmethod
    def _after_check(state: State) -> str:
        return "reception" if state.get("reason") else "ask_llm"

    @staticmethod
    def _after_llm(state: State) -> str:
        return "reception" if state.get("reason") else "act"

    def _build(self):
        graph = StateGraph(State)
        graph.add_node("ask_model", self._ask_model)
        graph.add_node("check_input", self._check_input)
        graph.add_node("ask_llm", self._ask_llm)
        graph.add_node("act", self._act)
        graph.add_node("reception", self._reception)
        graph.add_conditional_edges(START, self._entry, ["ask_model", "check_input"])
        graph.add_conditional_edges(
            "ask_model", self._after_model, ["reception", "check_input", "act", "ask_llm"]
        )
        graph.add_conditional_edges("check_input", self._after_check, ["reception", "ask_llm"])
        graph.add_conditional_edges("ask_llm", self._after_llm, ["reception", "act"])
        graph.add_edge("act", END)
        graph.add_edge("reception", END)
        return graph.compile()

    # --- one message ---

    def route(self, message: str) -> dict:
        start = self.clock()
        state = self.graph.invoke({"message": message, "path": []})
        seconds = self.clock() - start
        outcome: LlmOutcome | None = state.get("llm")
        record = {
            "mode": self.settings.mode,
            "ended_at": state["ended_at"],
            "action": state["action"],
            "path": state["path"],
            "reception_reason": state.get("reason"),
            "model_intent": state.get("model_intent"),
            "model_confidence": state.get("model_confidence"),
            "llm_status": state.get("llm_status"),
            "llm_answer": state.get("llm_answer"),
            "llm_tries": outcome.tries if outcome else 0,
            "llm_cost_usd": _cost(outcome),
            "llm_tries_without_cost": outcome.tries_without_cost if outcome else 0,
            "seconds": seconds,
            "cutoff": self.settings.cutoff if self.settings.mode == "hybrid" else None,
            "threshold": self.settings.threshold if self.settings.mode == "model_only" else None,
            "prompt_version": PROMPT_VERSION if self.settings.mode != "model_only" else None,
        }
        assert tuple(record) == RECORD_FIELDS
        return record
