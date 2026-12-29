"""M7 X2: the frozen settings and the setup order for the four-setup run."""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from hotel_router.llm_backup import message_id
from hotel_router.router_actions import ROOT
from hotel_router.router_clients import MAX_OUTPUT_TOKENS, _m3
from hotel_router.router_graph import HYBRID_CUTOFF, RECORD_FIELDS, Router, RouterSettings

SETUPS: tuple[str, ...] = ("model_only_none", "model_only_m4", "llm_only", "hybrid")
FROZEN_PATH = ROOT / "configs" / "m7_x2_frozen.json"

# PR 2 adds "scoring_sha256" to the file and to this list.
FROZEN_KEYS = tuple(
    "messages_path messages_sha256 prompt_path prompt_sha256 llm_model temperature "
    "max_output_tokens llm_timeout_s llm_max_tries model_timeout_s onnx_sha256 m4_threshold "
    "hybrid_cutoff max_llm_tries_per_setup setups order_rule warmup_messages app_sha256".split()
)
RECORD_COLUMNS = ("id", "gold", "off_list_kind", "setup", "turn", *RECORD_FIELDS)


class Refused(ValueError):
    """A check failed; the message names what differs."""


def load_frozen(path: Path = FROZEN_PATH) -> dict:
    frozen = json.loads(Path(path).read_text())
    missing = [key for key in FROZEN_KEYS if key not in frozen]
    if missing:
        raise Refused(f"frozen settings file {path} is missing: {', '.join(missing)}")
    return frozen


def settings_for(setup: str, frozen: dict) -> RouterSettings:
    tries = frozen["max_llm_tries_per_setup"]
    options = {
        "model_only_none": {"mode": "model_only", "threshold": None},
        "model_only_m4": {"mode": "model_only", "threshold": frozen["m4_threshold"]},
        "llm_only": {"mode": "llm_only", "max_llm_tries": tries},
        "hybrid": {"mode": "hybrid", "cutoff": frozen["hybrid_cutoff"], "max_llm_tries": tries},
    }
    if setup not in options:
        raise ValueError(f"unknown setup {setup!r}; expected one of {SETUPS}")
    return RouterSettings(**options[setup])


# Williams square: each setup takes each place once and follows every other once.
_A, _B, _C, _D = SETUPS
WILLIAMS = ((_A, _B, _D, _C), (_B, _C, _A, _D), (_C, _D, _B, _A), (_D, _A, _C, _B))


def setup_order(index: int) -> tuple[str, ...]:
    return WILLIAMS[index % len(WILLIAMS)]


def _sha(path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def preflight(frozen, messages_path, prompt_path, onnx_path, model_client, saved_val) -> None:
    """Refuse, naming the field, when anything differs from the frozen settings."""
    if list(frozen["setups"]) != list(SETUPS):
        raise Refused(f"setups differ: frozen {frozen['setups']}, code {list(SETUPS)}")
    for key, path in (
        ("messages_sha256", messages_path),
        ("prompt_sha256", prompt_path),
        ("onnx_sha256", onnx_path),
    ):
        if _sha(path) != frozen[key]:
            raise Refused(f"{key} differs from the frozen value (file {path})")
    for name, digest in frozen["app_sha256"].items():
        if _sha(ROOT / name) != digest:
            raise Refused(f"app_sha256 differs from the frozen value (file {name})")
    m3 = _m3()
    for key, now in (
        ("max_output_tokens", MAX_OUTPUT_TOKENS),
        ("llm_model", m3.MODEL),
        ("temperature", m3.TEMPERATURE),
        ("hybrid_cutoff", HYBRID_CUTOFF),
    ):
        if frozen[key] != now:
            raise Refused(f"{key} differs: frozen {frozen[key]!r}, code {now!r}")
    for row in saved_val.head(frozen["warmup_messages"]).itertuples():
        try:
            intent, confidence = model_client.predict(row.text)
        except Exception as error:
            raise Refused(f"service does not match the saved model: {error}") from error
        if intent != row.predicted or abs(confidence - float(row.confidence)) > 1e-4:
            raise Refused(
                "service does not match the saved model: "
                f"got ({intent}, {confidence}), saved ({row.predicted}, {row.confidence})"
            )


def load_records(path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame({c: pd.Series(dtype=str) for c in RECORD_COLUMNS})
    records = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(records.columns) != RECORD_COLUMNS:
        raise Refused(f"records file {path} has other columns: {list(records.columns)}")
    return records


def check_records(records: pd.DataFrame, messages: pd.DataFrame) -> None:
    if len(records) > len(SETUPS) * len(messages):
        raise Refused(f"records file has {len(records)} rows, more than this run can have")
    for k, row in enumerate(records.itertuples(index=False)):
        i = k // len(SETUPS)
        expected = (
            message_id(messages["text"].iloc[i]),
            messages["intent"].iloc[i],
            messages["off_list_kind"].iloc[i],
            setup_order(i)[k % len(SETUPS)],
        )
        expected += (str(k % len(SETUPS) + 1),)
        if (row.id, row.gold, row.off_list_kind, row.setup, row.turn) != expected:
            raise Refused(f"row {k} does not continue this run: expected {expected}")


def technical_stop(record: dict) -> str | None:
    """The reason to stop after saving this (string) record, else None."""
    llm_stops = {"failed": "llm_failed", "limit": "llm_call_limit"}
    if record["llm_status"] in llm_stops:
        return llm_stops[record["llm_status"]]
    path = record["path"].split(">")  # a 400 ends at once; an outage goes on to check_input
    unavailable = record["reception_reason"] == "service_unavailable" or "check_input" in path
    down = "ask_model" in path and not record["model_intent"] and unavailable
    return "model service unavailable" if down else None


def _as_text(value) -> str:
    return "" if value is None else ">".join(value) if isinstance(value, list) else str(value)


def _save(path, rows: list[dict]) -> None:
    with open(f"{path}.tmp", "w", newline="") as handle:
        pd.DataFrame(rows, columns=list(RECORD_COLUMNS), dtype=str).to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(f"{path}.tmp", path)


def run(messages: pd.DataFrame, routers: dict[str, Router], path) -> str:
    """Run every missing (message, setup) pair in order; save after each. "" when all done."""
    old = load_records(path)
    check_records(old, messages)
    total = len(SETUPS) * len(messages)
    if len(old) == total:
        raise Refused(f"records file {path} is already complete")
    rows = old.to_dict("records")
    for setup, router in routers.items():
        tries = old.loc[old["setup"] == setup, "llm_tries"].astype(int).sum()
        router.llm_tries_used = int(tries)
    for k in range(len(rows), total):
        i, turn = divmod(k, len(SETUPS))
        setup = setup_order(i)[turn]
        text = messages["text"].iloc[i]
        record = routers[setup].route(text)
        row = {
            "id": message_id(text),
            "gold": messages["intent"].iloc[i],
            "off_list_kind": messages["off_list_kind"].iloc[i],
            "setup": setup,
            "turn": str(turn + 1),
        } | {field: _as_text(record[field]) for field in RECORD_FIELDS}
        rows.append(row)
        _save(path, rows)
        reason = technical_stop(row)
        if reason:
            return f"stopped at message {i + 1} of {len(messages)}, {setup}: {reason}"
        if turn == len(SETUPS) - 1 and (i + 1) % 25 == 0:
            print(f"{i + 1} of {len(messages)} messages done")
    return ""
