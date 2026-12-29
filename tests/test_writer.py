"""M3 B2 unit 4: pure writer helpers and a real closed-port failure; no paid call.

Behaviour that needs a real OpenRouter reply (writing files, top-up, rejected replies,
script output) is not tested here and is listed as untested in the no-fakes follow-up.
"""

import inspect
import socket
from pathlib import Path

import pytest

from hotel_router.writer import (
    MODEL,
    _refuse_claude,
    _send,
    _top_up_instruction,
    call_writer,
    csv_from_reply,
    read_key,
    request_body,
    top_up_writer,
)

KEY = "sk-or-not-a-real-key-123"
CSV = 'text,intent\n"SENTINEL message","check_in"\n"another SENTINEL","check_out"\n'
BRIEF = b"Write messages.\r\n  Caf\xc3\xa9 \n\n"


def closed_url() -> str:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_request_body_is_exactly_the_brief():
    body = request_body(BRIEF.decode(), MODEL)
    assert body == {
        "model": MODEL,
        "messages": [{"role": "user", "content": BRIEF.decode()}],
        "max_tokens": 100000,
    }
    assert body["messages"][0]["content"].encode() == BRIEF


def test_top_up_instruction_is_exact():
    assert _top_up_instruction("check_hotel_facilities", 3) == (
        "In this reply, write only 3 new messages, all with the intent "
        "`check_hotel_facilities`. Return the same CSV format with its header."
    )


@pytest.mark.parametrize(
    "content",
    [CSV, f"```csv\n{CSV}```", f"```\n{CSV}```\n\n", CSV.rstrip("\n"), CSV + "\n\n"],
)
def test_fence_removed_and_ends_with_one_newline(content):
    assert csv_from_reply(content) == CSV


def test_only_one_fence_is_removed_and_inside_text_is_kept():
    assert csv_from_reply('text,intent\n"  a ``` b  ",check_in ') == (
        'text,intent\n"  a ``` b  ",check_in \n'
    )
    with pytest.raises(ValueError, match="first line"):
        csv_from_reply(f"```\n```\n{CSV}```\n```")


@pytest.mark.parametrize(
    "content", ["", "intent,text\na,b\n", "Here you go:\n" + CSV, "text,intent,tags\na,b,c\n"]
)
def test_wrong_header_is_refused_without_quoting_the_reply(content):
    with pytest.raises(ValueError, match="first line") as e:
        csv_from_reply(content)
    assert "SENTINEL" not in str(e.value) and "Here you go" not in str(e.value)


@pytest.mark.parametrize("model", ["anthropic/claude-sonnet", "x/CLAUDE-4"])
def test_claude_model_is_refused_before_the_call(model):
    with pytest.raises(ValueError, match="Claude"):
        _refuse_claude(model, "the requested model")
    with pytest.raises(ValueError, match="Claude"):
        call_writer(Path("missing-brief.txt"), KEY, Path("unused"), model=model)


def test_a_non_claude_model_is_allowed():
    _refuse_claude("openai/gpt-6.2-sol", "the requested model")


@pytest.mark.parametrize(
    "line",
    [
        f"OPENROUTER_API_KEY={KEY}",
        f'export OPENROUTER_API_KEY="{KEY}"',
        f"  OPENROUTER_API_KEY = '{KEY}'  ",
    ],
)
def test_read_key(tmp_path, line):
    env = tmp_path / ".env"
    env.write_text(f"# comment\nOTHER=1\n{line}\n")
    assert read_key(env) == KEY


@pytest.mark.parametrize(
    "text",
    [
        "OTHER=1\n",
        "OPENROUTER_API_KEY=\n",
        'OPENROUTER_API_KEY=""\n',
        f"#OPENROUTER_API_KEY={KEY}\n",
    ],
)
def test_missing_or_empty_key_raises(tmp_path, text):
    env = tmp_path / ".env"
    env.write_text(text)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY") as e:
        read_key(env)
    assert KEY not in str(e.value)


@pytest.mark.parametrize("value", [f"{KEY} # mine", f"{KEY}é"])
def test_key_unfit_for_a_header_raises_without_showing_it(tmp_path, value):
    env = tmp_path / ".env"
    env.write_text(f"OPENROUTER_API_KEY={value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY") as e:
        read_key(env)
    assert KEY not in str(e.value)


def test_send_against_a_closed_port_names_only_the_failure_and_hides_the_key():
    with pytest.raises(ValueError) as e:
        _send(closed_url(), {"Authorization": f"Bearer {KEY}"}, b"{}")
    assert str(e.value).startswith("request failed: ")
    assert KEY not in str(e.value)
    assert e.value.__suppress_context__


@pytest.mark.parametrize("function", [call_writer, top_up_writer])
def test_writer_functions_take_no_send_hook(function):
    assert "send" not in inspect.signature(function).parameters
