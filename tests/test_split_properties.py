"""Generated-input checks of split(): no message can leak between train, val and test.

Hypothesis builds many small datasets, including texts that repeat under other
intents with different case, punctuation or accents (the rows split() must keep
together), and runs the real split() on each. It covers every generated case,
not every possible input. See the verify-split skill.
"""

from unittest.mock import patch

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from hotel_router.bitext import split
from hotel_router.similarity import normalize

VARIANTS = [
    lambda t: t,
    str.upper,
    lambda t: t + "!!",
    lambda t: "  " + t.replace(" ", ", "),
    lambda t: t.replace("e", "é"),
]


@st.composite
def datasets(draw):
    n_intents = draw(st.integers(2, 4))
    intents = [f"intent_{k}" for k in range(n_intents)]
    rows = []
    for intent in intents:
        # At least 20 per intent: below about 10, sklearn's stratified split raises
        # (a loud stop, not a leak). Bitext has about 1,000 per intent.
        for i in range(draw(st.integers(20, 40))):
            rows.append((f"please help me with message {intent} number {i}", intent))
    base = list(rows)
    n_repeats = draw(st.integers(0, 15))
    for _ in range(n_repeats):
        text, original_intent = draw(st.sampled_from(base))
        variant = draw(st.sampled_from(VARIANTS))
        # Always another intent: same message, different label is the case split() must
        # handle. Same-intent copies never reach split(): remove_near_copies() drops them.
        intent = draw(st.sampled_from([i for i in intents if i != original_intent]))
        rows.append((variant(text), intent))
    order = draw(st.permutations(range(len(rows))))
    df = pd.DataFrame([rows[i] for i in order], columns=["text", "intent"])
    df.index = draw(st.permutations(range(1000, 1000 + len(df))))
    return df


SETTINGS = settings(
    max_examples=300, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow]
)


@SETTINGS
@given(datasets(), st.integers(0, 2**32 - 1))
def test_every_row_lands_in_exactly_one_part(df, seed):
    parts = split(df, seed=seed)
    all_rows = pd.concat(parts)
    assert not all_rows.index.duplicated().any(), "a row is in two parts (or twice in one)"
    assert sorted(all_rows.index) == sorted(df.index), "a row was lost or invented"
    pd.testing.assert_frame_equal(all_rows.sort_index(), df.sort_index())


@SETTINGS
@given(datasets(), st.integers(0, 2**32 - 1))
def test_no_normalized_text_in_two_parts(df, seed):
    # split() also calls check_no_shared_text, which raises on a leak. Switch it off
    # here so this assertion is an independent check and can fail on its own.
    names = ("train", "val", "test")
    with patch("hotel_router.bitext.check_no_shared_text"):
        parts = split(df, seed=seed)
    texts = {n: set(p["text"].map(normalize)) for n, p in zip(names, parts, strict=True)}
    assert not texts["train"] & texts["val"]
    assert not texts["train"] & texts["test"]
    assert not texts["val"] & texts["test"]


BASE = "please help me with message number 3"


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_normalizes_to_its_base_text(variant):
    # Fixed expected string, not normalize() judging itself: catches a normalize()
    # that stops lowercasing, stripping accents or collapsing punctuation.
    assert normalize(variant(BASE)) == BASE
