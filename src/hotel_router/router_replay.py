"""Replay saved model and LLM answers through the real M7 app: no call, no cost (B3)."""

import pandas as pd

from hotel_router.cutoff import join
from hotel_router.llm_backup import load_answers, message_id
from hotel_router.router_actions import NONE_ANSWER, RECEPTION
from hotel_router.router_clients import LlmOutcome
from hotel_router.router_graph import Router, RouterSettings


def load_saved_model(path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    df["confidence"] = df["confidence"].astype(float)
    return df


def load_e1(path, model_rows: pd.DataFrame) -> pd.DataFrame:
    """E1's answers on the model rows, with each message's text found by its id."""
    joined = join(model_rows, load_answers(path))
    text_by_id = dict(
        zip((message_id(t) for t in model_rows["text"]), model_rows["text"], strict=True)
    )
    return pd.DataFrame(
        {
            "text": [text_by_id[i] for i in joined["id"]],
            "gold": joined["gold"],
            "predicted": joined["llm_predicted"],
            "cost_usd": joined["cost_usd"],
        }
    )


class SavedModel:
    """The service, replaced by saved (intent, confidence) per message text."""

    def __init__(self, rows: pd.DataFrame):
        if not rows["text"].is_unique:
            raise ValueError("saved model rows need unique texts to be looked up")
        self.rows = {
            t: (p, float(c))
            for t, p, c in zip(rows["text"], rows["predicted"], rows["confidence"], strict=True)
        }

    def predict(self, text: str) -> tuple[str, float]:
        return self.rows[text]


class SavedLlm:
    """The LLM, replaced by its saved answer and cost per message text."""

    def __init__(self, rows: pd.DataFrame):
        if not rows["text"].is_unique:
            raise ValueError("saved LLM rows need unique texts to be looked up")
        self.rows = {}
        for i, (text, answer, cost) in enumerate(
            zip(rows["text"], rows["predicted"], rows["cost_usd"], strict=True)
        ):
            tries = int(rows["tries"].iloc[i]) if "tries" in rows else 1
            missing = (
                int(rows["tries_without_cost"].iloc[i])
                if "tries_without_cost" in rows
                else int(pd.isna(cost))
            )
            self.rows[text] = (answer, cost, tries, missing)

    def __contains__(self, text: str) -> bool:
        return text in self.rows

    def ask(self, text: str, tries_allowed: int | None = None) -> LlmOutcome:
        # KeyError: no saved answer for this text
        answer, cost, tries, missing = self.rows[text]
        cost = 0.0 if pd.isna(cost) else float(cost)
        if answer == "":
            return LlmOutcome("invalid", None, tries, cost, missing, "saved invalid answer")
        return LlmOutcome("ok", answer, tries, cost, missing)


def _expected_from_answer(answer: str) -> str:
    return RECEPTION if answer in ("", NONE_ANSWER) else answer


def replay_model_only(model_rows: pd.DataFrame, client=None) -> dict:
    """Model only: every message must give and end at its saved intent."""
    if client is None:
        client = SavedModel(model_rows)
    app = Router(RouterSettings(mode="model_only"), model_client=client)
    same = 0
    for text, predicted in zip(model_rows["text"], model_rows["predicted"], strict=True):
        record = app.route(text)
        same += record["model_intent"] == predicted and record["ended_at"] == predicted
    return {"rows": len(model_rows), "same": same}


def replay_llm_only(llm_rows: pd.DataFrame) -> dict:
    """LLM only: every message must end where the saved LLM answer says."""
    app = Router(RouterSettings(mode="llm_only"), llm_client=SavedLlm(llm_rows))
    same = sum(
        app.route(text)["ended_at"] == _expected_from_answer(answer)
        for text, answer in zip(llm_rows["text"], llm_rows["predicted"], strict=True)
    )
    return {"rows": len(llm_rows), "same": same}


def replay_hybrid(
    model_rows: pd.DataFrame, llm_rows: pd.DataFrame, cutoff: float, client=None
) -> dict:
    """Hybrid at `cutoff`. The expected path and end are worked out here, apart from the app.

    The expected side comes from the saved confidence: at or above `cutoff` the model's answer
    stays; below it the LLM answers, then the intent's action or reception for none_of_these or
    an empty answer. The hybrid itself uses `RouterSettings`'s default cut-off, so a wrong
    default fails the replay. The other counts come from the app's own records. A missing saved
    LLM answer fails (KeyError), never skips a message.
    """
    saved_llm = SavedLlm(llm_rows)
    answers = dict(zip(llm_rows["text"], llm_rows["predicted"], strict=True))
    app = Router(
        RouterSettings(mode="hybrid"),
        model_client=SavedModel(model_rows) if client is None else client,
        llm_client=saved_llm,
    )
    rows = same = in_list = right = sent_in = off_sent = off_caught = 0
    for text, gold, intent, confidence in zip(
        model_rows["text"],
        model_rows["gold"],
        model_rows["predicted"],
        model_rows["confidence"],
        strict=True,
    ):
        if confidence >= cutoff:
            expected_path, expected_end = ["ask_model", "act"], intent
        else:
            answer = answers[text]  # KeyError: a missing saved answer must fail
            expected_end = _expected_from_answer(answer)
            tail = "reception" if expected_end == RECEPTION else "act"
            expected_path = ["ask_model", "ask_llm", tail]
        record = app.route(text)
        rows += 1
        same += record["path"] == expected_path and record["ended_at"] == expected_end
        if gold:
            in_list += 1
            right += record["ended_at"] == gold
            sent_in += "ask_llm" in record["path"]
        else:
            sent = "ask_llm" in record["path"]
            off_sent += sent
            off_caught += sent and record["ended_at"] == RECEPTION
    return {
        "rows": rows,
        "same": same,
        "in_list": in_list,
        "in_list_right": right,
        "sent_in_list": sent_in,
        "off_list_sent": off_sent,
        "off_list_caught": off_caught,
    }
