"""B1: the 23 intents and the map from Bitext's 25 (data-audit B3, B4, merge of 2026-11-21)."""

from pathlib import Path

import pandas as pd
import pytest

from hotel_router.labels import BITEXT_INTENTS, INTENTS, to_intent

RAW_BITEXT = Path(__file__).resolve().parent.parent / "data/raw/bitext/bitext_hospitality.csv"


def test_there_are_exactly_23_distinct_intents():
    assert len(INTENTS) == 23
    assert len(set(INTENTS)) == 23


def test_bitext_has_25_distinct_intents():
    assert len(BITEXT_INTENTS) == 25
    assert len(set(BITEXT_INTENTS)) == 25


def test_every_bitext_intent_maps_to_one_of_the_23():
    mapped = {to_intent(name) for name in BITEXT_INTENTS}
    assert mapped == set(INTENTS)


def test_search_hotel_is_merged_into_book_hotel():
    assert to_intent("search_hotel") == "book_hotel"


def test_add_night_is_merged_into_change_hotel_reservation():
    assert to_intent("add_night") == "change_hotel_reservation"
    assert "add_to_reservation" not in INTENTS and "add_night" not in INTENTS
    assert "change_hotel_reservation" in INTENTS


def test_all_other_intents_keep_their_name():
    others = set(BITEXT_INTENTS) - {"search_hotel", "add_night"}
    assert len(others) == 23
    for name in others:
        assert to_intent(name) == name


def test_unknown_intent_stops_with_an_error_naming_it():
    with pytest.raises(ValueError, match="book_spa"):
        to_intent("book_spa")


@pytest.mark.skipif(not RAW_BITEXT.exists(), reason="raw Bitext not downloaded")
def test_bitext_list_matches_the_raw_file():
    raw_intents = set(pd.read_csv(RAW_BITEXT, usecols=["intent"])["intent"])
    assert raw_intents == set(BITEXT_INTENTS)
