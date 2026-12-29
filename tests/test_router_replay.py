"""M7 B3 unit 4: replay saved answers through the app. Made-up rows, plus the saved val files."""

from pathlib import Path

import pandas as pd
import pytest

from hotel_router.llm_backup import load_answers, message_id
from hotel_router.router_actions import NONE_ANSWER
from hotel_router.router_replay import (
    SavedLlm,
    SavedModel,
    load_e1,
    load_saved_model,
    replay_hybrid,
    replay_llm_only,
    replay_model_only,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_CSV = ROOT / "results/distilbert_varied_predictions_val_scaled.csv"
E1_CSV = ROOT / "results/m7_llm_backup_val.csv"


def model_rows():
    return pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "gold": ["check_in", "check_out", "check_menu", ""],
            "predicted": ["check_in", "check_in", "check_menu", "check_in"],
            "confidence": [0.95, 0.60, 0.90, 0.30],
        }
    )


def llm_rows():
    return pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "gold": ["check_in", "check_out", "check_menu", ""],
            "predicted": ["check_in", "check_out", "check_in", NONE_ANSWER],
            "cost_usd": [0.001, 0.002, 0.003, 0.004],
        }
    )


def test_saved_model_returns_the_saved_intent_and_confidence():
    assert SavedModel(model_rows()).predict("b") == ("check_in", 0.60)


def test_saved_model_refuses_duplicate_texts():
    rows = pd.concat([model_rows(), model_rows().iloc[:1]])
    with pytest.raises(ValueError, match="unique"):
        SavedModel(rows)


def test_saved_llm_replays_answer_and_cost_and_a_missing_text_is_an_error():
    llm = SavedLlm(llm_rows())
    outcome = llm.ask("b")
    assert (outcome.status, outcome.answer, outcome.cost_usd) == ("ok", "check_out", 0.002)
    with pytest.raises(KeyError):
        llm.ask("zzz")


def test_model_only_replay_matches_the_saved_intents():
    assert replay_model_only(model_rows()) == {"rows": 4, "same": 4}


def test_llm_only_replay_ends_where_the_saved_answer_says():
    # "d" answered none_of_these: it must end at reception, which counts as the same
    assert replay_llm_only(llm_rows()) == {"rows": 4, "same": 4}


@pytest.mark.skipif(not (MODEL_CSV.exists() and E1_CSV.exists()), reason="saved files missing")
def test_hybrid_confidence_exactly_at_the_cutoff_stays_with_the_model():
    model = load_saved_model(MODEL_CSV)
    e1 = load_e1(E1_CSV, model)
    at_cutoff = model.copy()
    row = next(i for i, c in enumerate(at_cutoff["confidence"]) if abs(c - 0.903827) < 1e-9)
    at_cutoff.loc[row, "confidence"] = 0.90
    result = replay_hybrid(at_cutoff, e1, cutoff=0.90)
    assert (result["rows"], result["same"], result["in_list"]) == (280, 280, 230)
    assert (result["in_list_right"], result["sent_in_list"]) == (225, 74)
    assert (result["off_list_sent"], result["off_list_caught"]) == (36, 36)


@pytest.mark.skipif(not (MODEL_CSV.exists() and E1_CSV.exists()), reason="saved files missing")
def test_hybrid_replay_fails_on_a_missing_saved_llm_answer():
    model = load_saved_model(MODEL_CSV)
    e1 = load_e1(E1_CSV, model)
    confidence = dict(zip(model["text"], model["confidence"], strict=True))
    row = next(i for i, text in enumerate(e1["text"]) if confidence[text] < 0.90)
    with pytest.raises(KeyError):
        replay_hybrid(model, e1.drop(index=row), cutoff=0.90)


@pytest.mark.skipif(not MODEL_CSV.exists(), reason="saved model predictions missing")
def test_saved_val_model_only_is_280_of_280():
    assert replay_model_only(load_saved_model(MODEL_CSV)) == {"rows": 280, "same": 280}


@pytest.mark.skipif(not (MODEL_CSV.exists() and E1_CSV.exists()), reason="saved files missing")
def test_e1_rows_load_as_280_with_unique_texts_and_the_same_ids_as_the_answers_file():
    model = load_saved_model(MODEL_CSV)
    e1 = load_e1(E1_CSV, model)
    answers = load_answers(E1_CSV)
    assert list(e1.columns) == ["text", "gold", "predicted", "cost_usd"]
    assert len(e1) == 280
    assert e1["text"].is_unique
    assert set(map(message_id, e1["text"])) == set(answers["id"])
    assert list(e1["gold"]) == list(answers["gold"])
    assert list(e1["predicted"]) == list(answers["predicted"])


@pytest.mark.skipif(not (MODEL_CSV.exists() and E1_CSV.exists()), reason="saved files missing")
def test_hybrid_uses_the_app_default_cutoff_not_the_argument():
    model = load_saved_model(MODEL_CSV)
    e1 = load_e1(E1_CSV, model)
    # Expected paths use 0.85; the app uses its own default 0.90, so rows in between differ.
    assert replay_hybrid(model, e1, cutoff=0.85)["same"] < 280


@pytest.mark.skipif(not (MODEL_CSV.exists() and E1_CSV.exists()), reason="saved files missing")
def test_hybrid_same_requires_the_same_path_and_not_only_the_end():
    model = load_saved_model(MODEL_CSV)
    e1 = load_e1(E1_CSV, model)
    changed = model.copy()
    row = next(
        i
        for i, (confidence, gold, predicted) in enumerate(
            zip(changed["confidence"], changed["gold"], changed["predicted"], strict=True)
        )
        if confidence >= 0.90 and gold and predicted == gold
    )
    changed.loc[row, "confidence"] = 0.30
    result = replay_hybrid(model, e1, cutoff=0.90, client=SavedModel(changed))
    # The app (changed confidence) asks the LLM and still ends at the same gold intent as the
    # saved model predicted; the saved-confidence path stays with the model. Only the path
    # differs, so `same` must be 279, not 280.
    assert result["same"] == 279


@pytest.mark.skipif(not (MODEL_CSV.exists() and E1_CSV.exists()), reason="saved files missing")
def test_e1_answers_replay_through_llm_only_and_hybrid():
    model = load_saved_model(MODEL_CSV)
    e1 = load_e1(E1_CSV, model)
    assert replay_llm_only(e1) == {"rows": 280, "same": 280}
    hybrid = replay_hybrid(model, e1, cutoff=0.90)
    assert hybrid == {
        "rows": 280,
        "same": 280,
        "in_list": 230,
        "in_list_right": 225,
        "sent_in_list": 74,
        "off_list_sent": 36,
        "off_list_caught": 36,
    }


def test_saved_llm_blank_cost_is_missing_and_an_empty_answer_is_invalid():
    rows = pd.DataFrame(
        {"text": ["a", "b"], "predicted": ["check_in", ""], "cost_usd": [float("nan"), 0.002]}
    )
    llm = SavedLlm(rows)
    first, second = llm.ask("a"), llm.ask("b")
    assert (first.status, first.cost_usd, first.tries_without_cost) == ("ok", 0.0, 1)
    assert (second.status, second.answer, second.cost_usd) == ("invalid", None, 0.002)
