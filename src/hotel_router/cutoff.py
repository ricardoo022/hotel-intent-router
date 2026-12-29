"""M7 X1: score the hybrid router at each cut-off on validation and pick one; no text."""

import pandas as pd

from hotel_router.llm_backup import FINAL, Refused, _ci95, message_id
from hotel_router.router_actions import NONE_ANSWER

CANDIDATES: tuple[float, ...] = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
MIN_RIGHT = 219  # 95% of the 230 in-list messages
MAX_SENT = 76  # a third of the 230 in-list messages
OFF_LIST_SHARE = 0.2

__all__ = ["Refused", "join", "table_row", "choose"]


def join(model: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """One row per message, in the answers file's order; refuses files that do not match."""
    ids = [message_id(t) for t in model["text"]]
    if len(set(ids)) != len(ids):
        raise Refused("model file: duplicate message ids")
    if set(ids) != set(answers["id"]) or answers["id"].duplicated().any():
        raise Refused("model file and answers file hold different messages")
    bad = answers[~answers["status"].isin(FINAL)]
    if len(bad):
        raise Refused(f"answers file: {len(bad)} rows are not final")
    by_id = pd.DataFrame(
        {
            "id": ids,
            "model_gold": model["gold"].to_numpy(),
            "model_predicted": model["predicted"].to_numpy(),
            "confidence": model["confidence"].astype(float).to_numpy(),
        }
    ).set_index("id")
    joined = answers.join(by_id, on="id")
    if (joined["gold"] != joined["model_gold"]).any():
        raise Refused("gold differs between model file and answers file")
    joined = joined.rename(columns={"predicted": "llm_predicted"})
    cols = ["id", "gold", "model_predicted", "confidence", "llm_predicted", "cost_usd"]
    return joined[cols].reset_index(drop=True)


def table_row(joined: pd.DataFrame, cutoff: float) -> dict:
    """The hybrid at one cut-off: keep the model at or above it, ask the LLM below it."""
    sent = joined["confidence"] < cutoff
    hybrid = joined["model_predicted"].where(~sent, joined["llm_predicted"])
    in_list = joined["gold"] != ""
    n_in = int(in_list.sum())
    right = int((in_list & (hybrid == joined["gold"])).sum())
    llm_right = int((in_list & (joined["llm_predicted"] == joined["gold"])).sum())
    off_sent = ~in_list & sent
    cost = joined["cost_usd"].fillna(0.0).where(sent, 0.0)
    mix = (1 - OFF_LIST_SHARE) * cost[in_list].mean() + OFF_LIST_SHARE * cost[~in_list].mean()
    sent_in = int((in_list & sent).sum())
    return {
        "cutoff": round(cutoff, 2),
        "in_list_right": right,
        "in_list_ci95": _ci95(right, n_in),
        "gap_points": round((llm_right - right) / n_in * 100, 2),
        "sent_in_list": sent_in,
        "sent_share": round(sent_in / n_in, 4),
        "off_list_sent": int(off_sent.sum()),
        "off_list_caught": int((off_sent & (joined["llm_predicted"] == NONE_ANSWER)).sum()),
        "cost_per_1000_usd": round(1000 * float(mix), 4),
        "meets": right >= MIN_RIGHT and sent_in <= MAX_SENT,
    }


def choose(rows: list[dict]) -> float | None:
    """The highest cut-off that meets both limits, or None."""
    meeting = [r["cutoff"] for r in rows if r["meets"]]
    return max(meeting) if meeting else None
