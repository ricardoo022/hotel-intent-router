"""B3: clean and split Bitext (data-audit B1, B2, B5; plan M1.1 item B3)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_router.bitext import (
    COLUMNS,
    check_no_shared_text,
    fix_templates,
    load,
    max_similarity_between_parts,
    nearest_same_intent,
    prepare,
    remove_near_copies,
    split,
)
from hotel_router.labels import INTENTS
from hotel_router.similarity import THRESHOLD, SimilarityModel, normalize

RAW_BITEXT = Path(__file__).resolve().parent.parent / "data/raw/bitext/bitext_hospitality.csv"
needs_bitext = pytest.mark.skipif(not RAW_BITEXT.exists(), reason="raw Bitext not downloaded")


def frame(rows):
    """rows: list of (text, intent). tags are filler."""
    return pd.DataFrame(
        {"text": [t for t, _ in rows], "intent": [i for _, i in rows], "tags": "BL"}
    )


# --- load ---


def test_load_keeps_text_intent_tags_in_that_order_and_relabels(tmp_path):
    csv = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "tags": ["B", "Z"],
            "instruction": ["find me a hotel", "add a night"],
            "category": ["BOOKING", "BOOKING"],
            "intent": ["search_hotel", "add_night"],
            "response": ["sure", "ok"],
        }
    ).to_csv(csv, index=False)
    df = load(csv)
    assert tuple(df.columns) == COLUMNS == ("text", "intent", "tags")
    assert df.intent.tolist() == ["book_hotel", "change_hotel_reservation"]
    assert df.text.tolist() == ["find me a hotel", "add a night"]


def test_load_stops_on_an_unknown_intent(tmp_path):
    csv = tmp_path / "raw.csv"
    pd.DataFrame({"instruction": ["x"], "intent": ["book_spa"], "tags": ["B"]}).to_csv(
        csv, index=False
    )
    with pytest.raises(ValueError, match="book_spa"):
        load(csv)


def test_load_keeps_messages_that_look_like_missing_values(tmp_path):
    csv = tmp_path / "raw.csv"
    csv.write_text("instruction,intent,tags\nNA,check_in,B\nNone,check_out,B\nnull,invoices,B\n")
    assert load(csv).text.tolist() == ["NA", "None", "null"]


def test_load_stops_on_an_empty_message(tmp_path):
    csv = tmp_path / "raw.csv"
    csv.write_text('instruction,intent,tags\nhello,check_in,B\n"  ",check_out,B\n')
    with pytest.raises(ValueError, match="empty"):
        load(csv)


# --- template fixes (<statio>, <statil> -> station) ---


def test_fix_templates_replaces_every_occurrence_and_counts_rows():
    df = frame(
        [
            ("shuttle to the <statio>", "shuttle_service"),
            ("<statio> or <statio>?", "shuttle_service"),
            ("transfer to the train <statil> please", "shuttle_service"),
            ("no template here", "check_in"),
        ]
    )
    fixed, n = fix_templates(df)
    assert n == 3
    assert fixed.text.tolist() == [
        "shuttle to the station",
        "station or station?",
        "transfer to the train station please",
        "no template here",
    ]
    assert df.text[0] == "shuttle to the <statio>"  # input not modified


# --- near-copy removal ---


@pytest.fixture
def small_model():
    texts = [
        "I want to check in early please",
        "i want to check in early, please!",
        "What time is breakfast served",
        "what time is breakfast served?",
        "Cancel my booking right now",
        "cancel my booking right now",
    ]
    return SimilarityModel().fit(texts)


def test_near_copies_keep_the_one_first_in_the_file(small_model):
    df = frame(
        [
            ("i want to check in early, please!", "check_in"),  # first: kept
            ("What time is breakfast served", "check_menu"),
            ("I want to check in early please", "check_in"),
        ]
    )  # copy of row 0: removed
    kept = remove_near_copies(df, small_model)
    assert kept.index.tolist() == [0, 1]


def test_same_wording_with_different_intents_is_kept(small_model):
    df = frame(
        [
            ("I want to check in early please", "check_in"),
            ("I want to check in early please", "check_out"),
        ]
    )
    assert len(remove_near_copies(df, small_model)) == 2


def test_exact_and_normalized_duplicates_are_removed(small_model):
    df = frame(
        [
            ("Cancel my booking right now", "cancel_hotel_reservation"),
            ("Cancel my booking right now", "cancel_hotel_reservation"),
            ("cancel my booking RIGHT now!!", "cancel_hotel_reservation"),
        ]
    )
    assert remove_near_copies(df, small_model).index.tolist() == [0]


def test_kept_rows_stay_in_file_order_with_their_original_index(small_model):
    df = frame(
        [
            ("What time is breakfast served", "check_menu"),
            ("Cancel my booking right now", "cancel_hotel_reservation"),
            ("I want to check in early please", "check_in"),
        ]
    )
    kept = remove_near_copies(df, small_model)
    assert kept.index.tolist() == [0, 1, 2]
    assert kept.equals(df)


# --- split ---


@pytest.fixture
def balanced():
    rows = [(f"message {intent} number {k}", intent) for intent in INTENTS[:4] for k in range(50)]
    return frame(rows)


def test_split_is_80_10_10_within_2_per_intent(balanced):
    train, val, test = split(balanced)
    for intent, n in balanced.intent.value_counts().items():
        for part, share in ((train, 0.8), (val, 0.1), (test, 0.1)):
            assert abs((part.intent == intent).sum() - n * share) <= 2


def test_split_parts_are_disjoint_and_cover_everything(balanced):
    train, val, test = split(balanced)
    idx = [*train.index, *val.index, *test.index]
    assert sorted(idx) == balanced.index.tolist()


def test_split_is_deterministic(balanced):
    a, b = split(balanced), split(balanced)
    for x, y in zip(a, b, strict=True):
        pd.testing.assert_frame_equal(x, y)


def test_split_parts_are_shuffled_not_in_file_order(balanced):
    # balanced is grouped by intent, like the raw file; a part in file order would be too
    for part in split(balanced):
        assert not part.index.is_monotonic_increasing


def test_split_changes_with_the_seed(balanced):
    assert split(balanced, seed=42)[1].index.tolist() != split(balanced, seed=7)[1].index.tolist()


def test_same_text_under_two_intents_goes_to_the_same_part(balanced):
    # spec: same wording, different intent = two messages, both kept; they must not
    # end up in different parts (that would put the same text in train and test)
    twins = frame(
        [(f"same words {k}", intent) for k in range(30) for intent in ("check_in", "check_out")]
    )
    data = pd.concat([balanced, twins], ignore_index=True)
    parts = split(data)  # would raise if a twin pair were split apart
    assert sum(map(len, parts)) == len(data)
    for part in parts:
        texts = part.text[part.text.str.startswith("same words")]
        assert (texts.value_counts() == 2).all()


def test_shared_normalized_text_between_parts_stops_with_an_error():
    a = frame([("Late check-out?", "check_out")])
    b = frame([("late CHECK OUT", "check_in")])
    with pytest.raises(ValueError, match="late check out"):
        check_no_shared_text({"train": a, "test": b})


# --- leakage measures ---


def test_nearest_same_intent_ignores_other_intents(small_model):
    ref = frame(
        [
            ("I want to check in early please", "check_out"),
            ("What time is breakfast served", "check_in"),
        ]
    )
    queries = frame([("I want to check in early please", "check_in")])
    assert nearest_same_intent(small_model, ref, queries).iloc[0] < 0.5


def test_an_empty_part_stops_the_leakage_measure(small_model):
    # an empty part would give NaN, and "NaN >= 0.9" is False: the B4 safety stop would not fire
    parts = {"train": frame([("Cancel my booking right now", "check_in")]), "val": frame([])}
    with pytest.raises(ValueError, match="val is empty"):
        max_similarity_between_parts(small_model, parts)


def test_max_similarity_between_parts_reports_each_pair(small_model):
    parts = {
        "train": frame([("I want to check in early please", "check_in")]),
        "val": frame([("i want to check in early, please!", "check_in")]),
        "test": frame([("Cancel my booking right now", "check_in")]),
    }
    out = max_similarity_between_parts(small_model, parts)
    assert set(out) == {("train", "val"), ("train", "test"), ("val", "test")}
    assert out[("train", "val")] > 0.99
    assert out[("train", "test")] < 0.5


# --- the real Bitext file ---


@pytest.fixture(scope="module")
def prepared():
    return prepare(RAW_BITEXT)


@needs_bitext
def test_no_template_placeholder_is_left_and_105_rows_were_fixed(prepared):
    assert prepared.n_template_fixed == 105  # 104 <statio> + 1 <statil>
    for part in (prepared.cleaned, prepared.train, prepared.val, prepared.test):
        assert not part.text.str.contains(r"<[^>]*>").any()


@needs_bitext
def test_no_two_kept_messages_of_the_same_intent_are_near_copies(prepared):
    X = prepared.model.transform(prepared.deduplicated.text)
    pos = pd.Series(np.arange(len(prepared.deduplicated)), index=prepared.deduplicated.index)
    for _, g in prepared.deduplicated.groupby("intent"):
        sims = (X[pos[g.index]] @ X[pos[g.index]].T).toarray()
        np.fill_diagonal(sims, 0)
        assert sims.max() < THRESHOLD


@needs_bitext
def test_counts_match_the_verified_results(prepared):
    assert len(prepared.raw) == 25_000
    assert len(prepared.deduplicated) == 16_805
    assert (len(prepared.train), len(prepared.val), len(prepared.test)) == (13_444, 1_680, 1_681)
    counts = prepared.train.intent.value_counts()
    assert (counts.min(), counts.idxmin()) == (405, "redeem_points")
    assert (counts.max(), counts.idxmax()) == (1_261, "book_hotel")


@needs_bitext
def test_every_intent_is_within_2_of_its_80_10_10_target(prepared):
    total = prepared.deduplicated.intent.value_counts()
    assert set(total.index) == set(INTENTS)
    for part, share in ((prepared.train, 0.8), (prepared.val, 0.1), (prepared.test, 0.1)):
        got = part.intent.value_counts().reindex(total.index, fill_value=0)
        assert (got - total * share).abs().max() <= 2


@needs_bitext
def test_no_normalized_text_is_in_two_parts(prepared):
    seen = [set(p.text.map(normalize)) for p in (prepared.train, prepared.val, prepared.test)]
    assert not (seen[0] & seen[1]) and not (seen[0] & seen[2]) and not (seen[1] & seen[2])


@needs_bitext
def test_highest_same_intent_similarity_between_parts_is_below_0_9(prepared):
    assert max(prepared.max_similarity_between_parts.values()) < THRESHOLD


@needs_bitext
def test_prepare_twice_gives_identical_output(prepared):
    again = prepare(RAW_BITEXT)
    for name in ("cleaned", "deduplicated", "train", "val", "test"):
        pd.testing.assert_frame_equal(getattr(prepared, name), getattr(again, name))
