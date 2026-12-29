"""M7 B3 unit 1: the 23 pretend actions and the versioned prompt file. No network."""

import hashlib
import json
from pathlib import Path

from hotel_router.labels import INTENTS
from hotel_router.router_actions import (
    ACTIONS,
    NONE_ANSWER,
    PROMPT_VERSION,
    RECEPTION,
    load_prompt,
)

ROOT = Path(__file__).resolve().parent.parent


def test_every_intent_has_exactly_one_pretend_action():
    assert set(ACTIONS) == set(INTENTS)
    assert len(ACTIONS) == 23
    assert all(text.strip() for text in ACTIONS.values())


def test_reception_and_none_are_not_intents():
    assert RECEPTION not in INTENTS
    assert NONE_ANSWER not in INTENTS


def test_prompt_loads_from_the_versioned_file_and_names_every_answer():
    prompt = load_prompt()
    assert NONE_ANSWER in prompt
    assert all(f"- {intent}:" in prompt for intent in INTENTS)


def test_prompt_matches_its_provenance_record():
    record = json.loads((ROOT / "configs/llm_prompt_none_v1.provenance.json").read_text())
    assert record["version"] == PROMPT_VERSION
    digest = hashlib.sha256(load_prompt().encode("utf-8")).hexdigest()
    assert digest == record["prompt_sha256"]
