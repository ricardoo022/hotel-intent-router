"""B2: near-copy similarity (data-audit B1; settings from notebook 01, cell 14)."""

from pathlib import Path

import numpy as np
import pytest

from hotel_router.bitext import fix_templates, load
from hotel_router.similarity import THRESHOLD, SimilarityModel, normalize

RAW_BITEXT = Path(__file__).resolve().parent.parent / "data/raw/bitext/bitext_hospitality.csv"
needs_bitext = pytest.mark.skipif(not RAW_BITEXT.exists(), reason="raw Bitext not downloaded")

BASE = "I'd like to add a person to my reservation, can I get some help?"
TYPO = "I'd like to ad a person to my reservation, can I get some help?"
UNRELATED = "What time does the shuttle to the airport leave?"


@pytest.fixture(scope="module")
def bitext_texts():
    # the exact texts the pipeline fits on: loaded, relabelled, template-fixed
    return fix_templates(load(RAW_BITEXT))[0]["text"].tolist()


@pytest.fixture(scope="module")
def model(bitext_texts):
    return SimilarityModel().fit(bitext_texts)


# --- normalize ---


def test_normalize_lowercases():
    assert normalize("Late CHECK-OUT") == "late check out"


def test_normalize_turns_non_letters_into_single_spaces():
    assert normalize("  room #204?!  please ") == "room 204 please"


def test_normalize_keeps_word_boundaries():
    assert normalize("check-in,please") == "check in please"


def test_normalize_strips_accents():
    assert normalize("Café in Zürich") == "cafe in zurich"


def test_normalize_treats_curly_and_straight_apostrophes_the_same():
    assert normalize("I’d like") == normalize("I'd like")


# --- similarity, fitted on Bitext ---


def test_threshold_is_0_9():
    assert THRESHOLD == 0.9


@needs_bitext
def test_identical_messages_score_at_least_0_999(model):
    assert model.similarity(BASE, BASE) >= 0.999


@needs_bitext
def test_one_letter_typo_is_a_near_copy(model):
    assert model.similarity(BASE, TYPO) >= THRESHOLD


@needs_bitext
def test_unrelated_message_is_not_a_near_copy(model):
    assert model.similarity(BASE, UNRELATED) < THRESHOLD


@needs_bitext
def test_fitting_twice_on_the_same_texts_gives_identical_scores(bitext_texts, model):
    sample = bitext_texts[:500]
    again = SimilarityModel().fit(bitext_texts)
    a = model.transform(sample)
    b = again.transform(sample)
    assert (a != b).nnz == 0
    assert np.array_equal((a @ a.T).toarray(), (b @ b.T).toarray())
