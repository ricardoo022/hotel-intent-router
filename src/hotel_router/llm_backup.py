"""M7 E1 answers file: one LLM answer per validation message, saved and resumed; no text."""

import hashlib
import math
import os
import time
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from hotel_router.router_actions import NONE_ANSWER

COLUMNS: tuple[str, ...] = (
    "id",
    "gold",
    "predicted",
    "status",
    "tries",
    "cost_usd",
    "tries_without_cost",
    "seconds",
    "prompt_sha256",
    "model",
)
RESERVE_USD = 0.005  # a try with no reported cost counts as this, so a missing cost cannot hide
FINAL = ("ok", "invalid")
OPEN = ("failed", "limit")
PROGRESS_EVERY = 25


class Refused(ValueError):
    """The saved rows or the caps do not fit what this run would do."""


def message_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_answers(path: str | Path) -> pd.DataFrame:
    """The answers file, or an empty frame with `COLUMNS` when it does not exist yet."""
    saved = pd.DataFrame({c: pd.Series(dtype=str) for c in COLUMNS})
    if Path(path).exists():
        saved = pd.read_csv(path, dtype=str, keep_default_na=False)
        if tuple(saved.columns) != COLUMNS:
            raise Refused(f"{path}: columns must be {list(COLUMNS)}, got {list(saved.columns)}")
    saved = saved.astype({"tries": int, "tries_without_cost": int, "seconds": float})
    saved["cost_usd"] = pd.to_numeric(saved["cost_usd"], errors="coerce")  # empty -> NaN
    return saved


def check_answers(saved, messages, prompt_sha256: str, model: str) -> None:
    """Refuse, naming the mismatch, any saved file that this run would not continue exactly."""
    if tuple(saved.columns) != COLUMNS:
        raise Refused(f"columns must be {list(COLUMNS)}, got {list(saved.columns)}")
    if len(saved) > len(messages):
        raise Refused(f"{len(saved)} saved rows, {len(messages)} messages")
    for i, row in enumerate(saved.to_dict("records")):
        line = i + 2  # line 1 is the header
        expected = {
            "id": message_id(messages["text"].iloc[i]),
            "gold": messages["intent"].iloc[i],
            "prompt_sha256": prompt_sha256,
            "model": model,
        }
        for column, want in expected.items():
            if row[column] != want:
                raise Refused(f"row {line}: {column} {row[column]!r} is not {want!r}")
        status = row["status"]
        if status not in FINAL + OPEN or (status in OPEN and i < len(saved) - 1):
            raise Refused(f"row {line}: status {status!r} is unknown or an early open row")


def finished(saved: pd.DataFrame, messages: pd.DataFrame) -> bool:
    return len(saved) == len(messages) and bool(saved["status"].isin(FINAL).all())


def _ci95(hits: int, total: int) -> list[float] | None:
    """Wilson 95% interval for `hits` of `total`, 4 decimals; None when there are no rows."""
    if not total:
        return None
    return [round(v, 4) for v in binomtest(hits, total).proportion_ci(method="wilson")]


def count_answers(rows) -> dict:
    """Score `gold` and `predicted` from any answers frame: in-list and off-list, invalid apart."""
    in_list, off_list = rows[rows["gold"] != ""], rows[rows["gold"] == ""]
    in_right = int((in_list["predicted"] == in_list["gold"]).sum())
    off_caught = int((off_list["predicted"] == NONE_ANSWER).sum())
    return {
        "in_list": len(in_list),
        "in_list_right": in_right,
        "in_list_ci95": _ci95(in_right, len(in_list)),
        "in_list_called_none": int((in_list["predicted"] == NONE_ANSWER).sum()),
        "off_list": len(off_list),
        "off_list_caught": off_caught,
        "off_list_ci95": _ci95(off_caught, len(off_list)),
        "invalid_in_list": int((in_list["predicted"] == "").sum()),
        "invalid_off_list": int((off_list["predicted"] == "").sum()),
    }


def _cost(row: dict) -> float:
    return 0.0 if pd.isna(row["cost_usd"]) else float(row["cost_usd"])


def _counted(row: dict) -> float:
    """Money the caps count for one row: reported costs plus the reserve for each missing one."""
    return _cost(row) + RESERVE_USD * row["tries_without_cost"]


def _allowed(rows: list[dict], max_usd: float, max_tries: int) -> tuple[int, str]:
    """Tries both caps allow over the whole file, and the cap that stops the run."""
    tries = sum(r["tries"] for r in rows)
    left = max_usd - sum(_counted(r) for r in rows)
    fits = math.floor(round(left / RESERVE_USD, 9)) if left > 0 else 0  # round away float noise
    cap = "tries limit" if max_tries - tries < 1 else "spending cap"
    return min(max_tries - tries, fits), cap


def _save(path: str | Path, rows: list[dict]) -> None:
    """Write beside the target and swap in, so a crash leaves the old file or the new one."""
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    frame["cost_usd"] = ["" if pd.isna(c) else f"{c:.8f}" for c in frame["cost_usd"]]
    frame["seconds"] = [f"{s:.3f}" for s in frame["seconds"]]
    frame.to_csv(f"{path}.tmp", index=False)
    os.replace(f"{path}.tmp", path)


def run(messages, client, path, *, prompt_sha256, model, max_usd, max_tries) -> str:
    """Ask each unanswered message and save it; "" when finished, else why it stopped.
    Both caps count the whole file, so a resumed run spends only what is left."""
    if not math.isfinite(max_usd):
        raise Refused(f"max_usd must be a finite number, got {max_usd}")
    saved = load_answers(path)
    check_answers(saved, messages, prompt_sha256, model)
    if finished(saved, messages):
        raise Refused(f"{path}: already finished, {len(saved)} of {len(messages)} messages")

    zeros = {"tries": 0, "tries_without_cost": 0, "cost_usd": 0.0, "seconds": 0.0}
    rows = saved.to_dict("records")
    start = zeros | (rows.pop() if rows and rows[-1]["status"] in OPEN else {})
    total = len(messages)
    for i in range(len(rows), total):
        allowed, cap = _allowed([*rows, start], max_usd, max_tries)
        if allowed < 1:
            return f"stopped at message {i + 1} of {total}: the {cap} allows no more tries"
        at = time.perf_counter()
        outcome = client.ask(messages["text"].iloc[i], tries_allowed=allowed)
        seconds = time.perf_counter() - at
        cost = _cost(start) + outcome.cost_usd
        tries = start["tries"] + outcome.tries
        missing = start["tries_without_cost"] + outcome.tries_without_cost
        rows.append(
            {
                "id": message_id(messages["text"].iloc[i]),
                "gold": messages["intent"].iloc[i],
                "predicted": outcome.answer or "",
                "status": outcome.status,
                "tries": tries,
                "cost_usd": cost if tries > missing else float("nan"),  # empty if none reported
                "tries_without_cost": missing,
                "seconds": start["seconds"] + seconds,
                "prompt_sha256": prompt_sha256,
                "model": model,
            }
        )
        start = zeros
        _save(path, rows)
        if outcome.status in OPEN:
            return f"stopped at message {i + 1} of {total}: {outcome.status} ({outcome.detail})"
        if len(rows) % PROGRESS_EVERY == 0:
            counted = sum(_counted(r) for r in rows)
            print(f"{len(rows)} of {total} messages saved, {counted:.4f} USD counted")
    return ""
