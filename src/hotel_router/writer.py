"""Writer calls through OpenRouter (plan M3 B2).

The writer model gets the brief file as its only message; a top-up call adds one
instruction to it and appends the new rows. Standard library HTTP only.
No error or output carries the key or message text, and a paid reply that
fails a check is saved so it is not lost.
"""

import csv
import datetime
import hashlib
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

from hotel_router.labels import INTENTS
from hotel_router.similarity import normalize
from hotel_router.varied import COLUMNS, load_written

MODEL = "openai/gpt-6.2-sol"
URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOKENS = 100000
TIMEOUT_SECONDS = 1800
KEY_NAME = "OPENROUTER_API_KEY"
HEADER = "text,intent"
REJECTED = "writer_reply_rejected.txt"
_FENCE = "```"


def read_key(env_path: str | Path) -> str:
    """The key from a .env file. Errors never quote a line of the file."""
    try:
        lines = Path(env_path).read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        raise ValueError(f"{env_path}: not valid UTF-8") from None
    key = ""
    for line in lines:
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == KEY_NAME:
            key = value.strip()
            if len(key) >= 2 and key[0] == key[-1] and key[0] in "\"'":
                key = key[1:-1]
    if not key:
        raise ValueError(f"{env_path}: {KEY_NAME} is missing or empty")
    if not all("!" <= c <= "~" for c in key):
        raise ValueError(f"{env_path}: {KEY_NAME} has spaces or non-ASCII characters")
    return key


def request_body(brief: str, model: str) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": brief}],
        "max_tokens": MAX_TOKENS,
    }


def csv_from_reply(content: str) -> str:
    """The CSV in the reply: one surrounding code fence removed, nothing else edited."""
    lines = content.strip("\r\n").split("\n")
    if len(lines) >= 2 and lines[0].startswith(_FENCE) and lines[-1].strip() == _FENCE:
        lines = lines[1:-1]
    if not lines or lines[0].rstrip("\r") != HEADER:
        raise ValueError(f"reply: first line must be {HEADER}")
    return "\n".join(lines).rstrip("\r\n") + "\n"


def _api_message(raw: bytes) -> str | None:
    """The `error.message` of an API reply, if it has one."""
    try:
        return str(json.loads(raw)["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return None


def _send(url: str, headers: dict, data: bytes) -> bytes:
    """POST and return the raw reply."""
    try:
        request = urllib.request.Request(url, data=data, method="POST")
        for name, value in headers.items():
            # Unredirected: a redirect target never gets the key.
            request.add_unredirected_header(name, value)
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.read()
    except urllib.error.HTTPError as e:
        message = _api_message(e.read()) or "no error message"
        key = headers.get("Authorization", "").removeprefix("Bearer ")
        if key:
            message = message.replace(key, "[key]")
        raise ValueError(f"HTTP {e.code}: {message}") from None
    except Exception as e:
        # Only the type: the message can quote a header, and so the key.
        raise ValueError(f"request failed: {type(e).__name__}") from None


def _refuse_claude(model: str, what: str) -> None:
    if "claude" in model.lower():
        raise ValueError(f"{what} is a Claude model; the writer must be another family")


def _check_reply(raw: bytes) -> tuple[dict, bytes]:
    """(parsed reply, CSV bytes). Raises ValueError without quoting the message text."""
    try:
        reply = json.loads(raw)
        if "choices" not in reply and (message := _api_message(raw)):
            raise ValueError(f"reply: API error: {message}")
        choice = reply["choices"][0]
        finish, content = choice["finish_reason"], choice["message"]["content"]
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, IndexError, TypeError):
        raise ValueError("reply: not the expected JSON") from None
    if finish != "stop":
        raise ValueError(f"reply: finish_reason is {finish!r}, not 'stop' (cut off or refused)")
    served = reply.get("model")
    if not isinstance(served, str) or not served.strip():
        raise ValueError("reply: no served model")
    _refuse_claude(served, "reply: the served model")
    if not isinstance(content, str):
        raise ValueError("reply: no message text")
    try:
        return reply, csv_from_reply(content).encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("reply: message text is not valid Unicode") from None


def _paid_call(message: str, key: str, out_dir: Path, model: str, check) -> tuple:
    """Send one user message and return check(raw reply); a refused reply is saved."""
    data = json.dumps(request_body(message, model)).encode("utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    raw = _send(URL, headers, data)
    try:
        return check(raw)
    except ValueError as e:
        rejected = out_dir / REJECTED
        with open(rejected, "ab") as f:  # append: an earlier paid reply is kept
            f.write(raw.replace(key.encode(), b"[key]") + b"\n")
        raise ValueError(f"{str(e).replace(key, '[key]')}; reply saved to {rejected}") from None


def _write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def call_writer(
    brief_path: str | Path,
    key: str,
    out_dir: str | Path,
    model: str = MODEL,
    today: str | None = None,
) -> dict:
    """One paid call: writes written.csv and writer_meta.json, returns the meta."""
    _refuse_claude(model, "the requested model")
    out_dir = Path(out_dir)
    written, meta_path = out_dir / "written.csv", out_dir / "writer_meta.json"
    for path in (written, meta_path):  # before the paid call
        if path.exists():
            raise ValueError(f"{path} already exists; no call was made")
    brief = Path(brief_path).read_bytes()
    reply, csv_bytes = _paid_call(brief.decode("utf-8"), key, out_dir, model, _check_reply)

    meta = {
        "model": model,
        "version": reply["model"],
        "date": today or datetime.date.today().isoformat(),
        "temperature": "default",
        "brief_sha256": hashlib.sha256(brief).hexdigest(),
        "response_id": reply.get("id"),
        "finish_reason": "stop",
        "usage": reply.get("usage"),
    }
    written.write_bytes(csv_bytes)
    _write_meta(meta_path, meta)
    return meta


# --- top-up call ---


def _top_up_instruction(intent: str, count: int) -> str:
    return (
        f"In this reply, write only {count} new messages, all with the intent `{intent}`. "
        "Return the same CSV format with its header."
    )


def _check_top_up_reply(raw: bytes, intent: str) -> tuple[dict, bytes, int]:
    """(parsed reply, data rows without the header, row count). Errors name rows by number."""
    reply, csv_bytes = _check_reply(raw)
    # strict: an unclosed quote would swallow every row appended after it
    reader = csv.reader(io.StringIO(csv_bytes.decode("utf-8"), newline=""), strict=True)
    try:
        rows = [row for row in list(reader)[1:] if row]
    except csv.Error:
        raise ValueError("reply: not readable as CSV") from None
    for number, row in enumerate(rows, start=1):
        if len(row) != len(COLUMNS):
            raise ValueError(f"reply: data row {number}: expected 2 fields, got {len(row)}")
        if not normalize(row[0]):
            raise ValueError(f"reply: data row {number}: empty message (no letters or digits)")
        if row[1] != intent:
            raise ValueError(f"reply: data row {number}: intent is not {intent}")
    return reply, csv_bytes.partition(b"\n")[2], len(rows)


def _read_meta(path: Path) -> dict:
    """The first call's meta, with what a top-up needs. Errors never quote the file."""
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise ValueError(f"{path}: not valid JSON") from None
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: must be a JSON object")
    for name in ("model", "brief_sha256"):
        if not isinstance(meta.get(name), str) or not meta[name].strip():
            raise ValueError(f"{path}: {name} must be a non-empty string")
    if not isinstance(meta.get("additions", []), list):
        raise ValueError(f"{path}: additions must be a list")
    return meta


def top_up_writer(
    brief_path: str | Path,
    key: str,
    out_dir: str | Path,
    intent: str,
    count: int,
    today: str | None = None,
) -> dict:
    """One paid call for more rows of one intent: appends them, returns the updated meta."""
    if intent not in INTENTS:  # every check up to the call: before paying
        raise ValueError(f"intent is not one of the {len(INTENTS)}; no call was made")
    if count < 1:
        raise ValueError("count must be at least 1; no call was made")
    out_dir = Path(out_dir)
    written, meta_path = out_dir / "written.csv", out_dir / "writer_meta.json"
    for path in (Path(brief_path), written, meta_path):
        if not path.is_file():
            raise ValueError(f"{path} is missing; no call was made")
    meta = _read_meta(meta_path)
    _refuse_claude(meta["model"], "the first call's model")
    brief = Path(brief_path).read_bytes()
    if hashlib.sha256(brief).hexdigest() != meta["brief_sha256"]:
        raise ValueError(f"{brief_path}: sha256 differs from brief_sha256 in {meta_path}")
    load_written(written)
    before = written.read_bytes()

    instruction = _top_up_instruction(intent, count)
    text = brief.decode("utf-8")
    message = text + ("\n" if text.endswith("\n") else "\n\n") + instruction
    reply, added, rows = _paid_call(
        message, key, out_dir, meta["model"], lambda raw: _check_top_up_reply(raw, intent)
    )

    entry = {
        "intent": intent,
        "count_requested": count,
        "rows_received": rows,
        "extra_instruction": instruction,
        "version": reply["model"],
        "date": today or datetime.date.today().isoformat(),
        "response_id": reply.get("id"),
        "usage": reply.get("usage"),
        "written_sha256_before": hashlib.sha256(before).hexdigest(),
    }
    meta["additions"] = [*meta.get("additions", []), entry]
    written.write_bytes(before + (b"" if before.endswith(b"\n") else b"\n") + added)
    _write_meta(meta_path, meta)
    return meta
