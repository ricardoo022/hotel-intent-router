"""M1.2 B1: the synthetic set check (input checks, three similarity checks, report)."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.synthetic import (
    BitextReference,
    build_reference,
    check_against_bitext,
    file_report,
    known_words_only,
    load_review,
    load_synthetic,
    similar_pairs,
    synthetic_report,
    variety,
    write_report,
)

REPO = Path(__file__).resolve().parent.parent
RAW_BITEXT = REPO / "data/raw/bitext/bitext_hospitality.csv"
needs_bitext = pytest.mark.skipif(not RAW_BITEXT.exists(), reason="raw Bitext not downloaded")

BITEXT = pd.DataFrame(
    {
        "text": [
            "i want to cancel my hotel reservation",
            "how do i check in at the hotel",
            "i need to change my reservation dates",
            "can i bring my cat to the hotel",
            "i want to cancel my hotel reservation now",
            "where can i park my car",
        ],
        "intent": [
            "cancel_hotel_reservation",
            "check_in",
            "change_hotel_reservation",
            "bring_pets",
            "cancel_hotel_reservation",
            "book_parking_space",
        ],
    }
)


@pytest.fixture(scope="module")
def ref() -> BitextReference:
    return BitextReference.fit(BITEXT["text"], BITEXT["intent"])


def write_csv(path: Path, rows: list[tuple], probes: bool = False) -> Path:
    """Rows of (text, intent) or (text, intent, note). A missing note is filled in the valid way:
    probes get a shortcut, off-list set rows get a kind, in-list set rows get none."""
    note = "shortcut" if probes else "off_list_kind"
    full = [
        r if len(r) == 3 else (*r, "dates" if probes else ("" if r[1] else "room service"))
        for r in rows
    ]
    pd.DataFrame(full, columns=["text", "intent", note]).to_csv(
        path, index=False, lineterminator="\n"
    )
    return path


# --- input checks ---


def test_load_keeps_none_and_na_as_text(tmp_path):
    df = load_synthetic(write_csv(tmp_path / "s.csv", [("None", "check_in"), ("NA", "")]))
    assert df["text"].tolist() == ["None", "NA"]
    assert df["line"].tolist() == [2, 3]
    assert df["intent"].tolist() == ["check_in", ""]


def test_empty_message_is_rejected_naming_the_line(tmp_path):
    path = write_csv(tmp_path / "s.csv", [("hello", "check_in"), ("   ", "check_in")])
    with pytest.raises(ValueError, match="line 3"):
        load_synthetic(path)


def test_lines_are_physical_lines_despite_blank_lines_and_multiline_messages(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text(
        'text,intent,off_list_kind\n"line one\nstill line one",book_hotel,\n'
        "hello,,spa\n\n???,,spa\n"
    )
    with pytest.raises(ValueError, match="line 6"):
        load_synthetic(path)


def test_message_without_letters_or_digits_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"line 2.*no letters or digits"):
        load_synthetic(write_csv(tmp_path / "s.csv", [("!!!", "")]))


def test_row_with_missing_field_is_rejected_naming_the_line(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("text,intent,off_list_kind\nhello,check_in,\njust text\n")
    with pytest.raises(ValueError, match="line 3.*fields"):
        load_synthetic(path)


def test_unknown_intent_is_rejected_naming_the_line(tmp_path):
    path = write_csv(tmp_path / "s.csv", [("hello", "search_hotel")])
    with pytest.raises(ValueError, match=r"line 2.*search_hotel.*not one of the 23"):
        load_synthetic(path)


def test_empty_intent_means_off_list_in_a_set(tmp_path):
    assert load_synthetic(write_csv(tmp_path / "s.csv", [("play some jazz", "")]))[
        "intent"
    ].tolist() == [""]


def test_probe_with_empty_intent_is_rejected(tmp_path):
    path = write_csv(tmp_path / "p.csv", [("cancel the spa", "")], probes=True)
    with pytest.raises(ValueError, match="line 2"):
        load_synthetic(path, probes=True)


def test_wrong_columns_are_rejected(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("text,intent,tags\nhello,check_in,B\n")
    with pytest.raises(ValueError, match="columns"):
        load_synthetic(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("text,intent,off_list_kind\n")
    with pytest.raises(ValueError, match="no messages"):
        load_synthetic(path)


def test_off_list_row_without_a_kind_is_rejected(tmp_path):
    path = write_csv(tmp_path / "s.csv", [("hello", "check_in"), ("play some jazz", "", "")])
    with pytest.raises(ValueError, match=r"line 3.*off_list_kind"):
        load_synthetic(path)


def test_in_list_row_with_a_kind_is_rejected(tmp_path):
    path = write_csv(tmp_path / "s.csv", [("late checkout?", "check_out", "room service")])
    with pytest.raises(ValueError, match=r"line 2.*off_list_kind"):
        load_synthetic(path)


def test_probe_without_a_shortcut_is_rejected(tmp_path):
    path = write_csv(
        tmp_path / "p.csv",
        [("my dates changed, move it", "change_hotel_reservation", " ")],
        probes=True,
    )
    with pytest.raises(ValueError, match=r"line 2.*shortcut"):
        load_synthetic(path, probes=True)


def test_set_and_probe_files_need_their_own_notes_column(tmp_path):
    with pytest.raises(ValueError, match="columns"):
        load_synthetic(write_csv(tmp_path / "s.csv", [("hi", "check_in")]), probes=True)
    with pytest.raises(ValueError, match="columns"):
        load_synthetic(write_csv(tmp_path / "p.csv", [("hi", "check_in")], probes=True))


def test_notes_are_kept_for_the_report(tmp_path):
    s = load_synthetic(
        write_csv(tmp_path / "s.csv", [("towels please", "", "housekeeping"), ("hi", "check_in")])
    )
    assert s["off_list_kind"].tolist() == ["housekeeping", ""]
    p = load_synthetic(
        write_csv(tmp_path / "p.csv", [("x", "check_in", "late")], probes=True), probes=True
    )
    assert p["shortcut"].tolist() == ["late"]


# --- check 1: against Bitext, any intent, with the second pass ---


def test_known_words_only_drops_words_bitext_never_uses(ref):
    assert (
        known_words_only("Cancel my reservation for Wojciechowski!", ref.known_words)
        == "cancel my reservation"
    )


def test_bitext_copy_under_another_label_is_rejected(ref):
    df = pd.DataFrame(
        {"text": ["I want to cancel my hotel reservation"], "intent": ["change_hotel_reservation"]}
    )
    row = check_against_bitext(ref, df).iloc[0]
    assert row["score"] >= 0.9 and row["rejected"]
    assert row["nearest_intent"] == "cancel_hotel_reservation"


def test_different_message_passes(ref):
    df = pd.DataFrame(
        {"text": ["Is the rooftop bar open to non-residents tonight?"], "intent": [""]}
    )
    row = check_against_bitext(ref, df).iloc[0]
    assert not row["rejected"] and row["score"] < 0.8


def test_off_list_message_is_checked_too(ref):
    df = pd.DataFrame({"text": ["how do i check in at the hotel"], "intent": [""]})
    assert check_against_bitext(ref, df).iloc[0]["rejected"]


# --- checks 2 and 3: between files and within a file ---


def test_within_file_never_pairs_a_message_with_itself(ref):
    df = pd.DataFrame(
        {
            "text": ["parking?", "Is the rooftop bar open tonight?"],
            "intent": ["book_parking_space", ""],
        }
    )
    assert similar_pairs(ref, df) == []


def test_between_files_reports_both_lines(ref):
    a = pd.DataFrame(
        {
            "text": ["Is the rooftop bar open tonight?", "parking?"],
            "intent": ["", "book_parking_space"],
        }
    )
    b = pd.DataFrame(
        {
            "text": ["unrelated words about breakfast", "is the rooftop bar open tonight"],
            "intent": ["", ""],
        }
    )
    pairs = similar_pairs(ref, a, b)
    assert [(p["line_a"], p["line_b"]) for p in pairs] == [(2, 3)]


# --- variety measures (for B2/B3 acceptance) ---


def test_variety_counts_lengths_numbers_and_openings(ref):
    df = pd.DataFrame(
        {
            "text": [
                "parking?",
                "Hi there, room 412 needs towels",
                "Hi there, can I check in early",
                "Hi there, is breakfast included",
                " ".join(["word"] * 31),
            ],
            "intent": ["book_parking_space", "", "check_in", "", ""],
        }
    )
    v = variety(ref, df)
    assert v["words_min"] == 1 and v["words_max"] == 31
    assert v["share_under_5_words"] == pytest.approx(0.2)
    assert v["share_over_30_words"] == pytest.approx(0.2)
    assert v["share_with_a_digit"] == pytest.approx(0.2)
    assert v["openings_used_more_than_twice"] == {}
    b = v["bitext_train_mean_nearest_neighbour_similarity"]
    assert b["sample_size"] == 5 and b["samples"] == 20


def test_variety_flags_an_opening_used_three_times(ref):
    df = pd.DataFrame(
        {
            "text": [
                "Hi there friend, a",
                "hi there friend b",
                "Hi, there friend: c",
                "other text",
            ],
            "intent": ["", "", "", ""],
        }
    )
    assert variety(ref, df)["openings_used_more_than_twice"] == {"hi there friend": 3}


def test_nearest_neighbour_is_never_the_message_itself(ref):
    df = pd.DataFrame(
        {"text": ["can i bring my cat", "where can i park my car"], "intent": ["", ""]}
    )
    v = variety(ref, df)
    pair = float(
        (ref.model.transform(df["text"])[0] @ ref.model.transform(df["text"])[1].T).toarray()[0, 0]
    )
    assert v["mean_nearest_neighbour_similarity"] == pytest.approx(pair, abs=1e-4) and pair < 1


def test_bitext_figure_uses_random_samples_of_the_variety_pool():
    pool = ["how do i check in at the hotel"] * 3 + [
        f"message number {w} about {w}{w}" for w in "abcdefghijklmnopqrstuvwxyz"
    ]
    r = BitextReference.fit(BITEXT["text"], BITEXT["intent"], variety_texts=pool)
    from hotel_router.synthetic import bitext_nearest_neighbour

    b = bitext_nearest_neighbour(r, 3)
    assert b["mean"] < 1.0  # the first 3 pool rows are identical: taking them would give 1.0
    assert b == bitext_nearest_neighbour(r, 3)


# --- report ---


def files(ref):
    val = pd.DataFrame(
        {
            "text": ["Is the rooftop bar open tonight?", "i want to cancel my hotel reservation"],
            "intent": ["", "cancel_hotel_reservation"],
            "off_list_kind": ["bar hours", ""],
        }
    )
    probes = pd.DataFrame(
        {
            "text": ["my travel dates changed, can I move the stay"],
            "intent": ["change_hotel_reservation"],
            "shortcut": ["dates"],
        }
    )
    return {"synthetic_val": val, "synthetic_val_probes": probes}


def test_report_lists_failures_and_fails(ref):
    report = synthetic_report(ref, files(ref))
    assert report["passed"] is False
    rejected = report["files"]["synthetic_val"]["bitext_check"]["rejected"]
    assert [r["line"] for r in rejected] == [3]
    assert report["written_by"] == "claude-opus-5-5"
    assert report["files"]["synthetic_val"]["off_list"] == 1
    assert report["files"]["synthetic_val"]["rows_per_intent"] == {"cancel_hotel_reservation": 1}
    assert set(report["versions"]) >= {"python", "scikit-learn", "numpy", "scipy", "pandas"}
    assert report["seed"] == 42 and "raw_bitext_sha256" in report


def test_report_lists_off_list_kinds_and_each_probe_shortcut(ref):
    report = synthetic_report(ref, files(ref))
    assert report["files"]["synthetic_val"]["off_list_kinds"] == {"bar hours": 1}
    assert "probes" not in report["files"]["synthetic_val"]
    probes = report["files"]["synthetic_val_probes"]
    assert probes["probes"] == [
        {
            "line": 2,
            "intent": "change_hotel_reservation",
            "shortcut": "dates",
            "text": "my travel dates changed, can I move the stay",
        }
    ]
    assert "off_list_kinds" not in probes


def test_report_passes_on_clean_files(ref):
    clean = {
        "synthetic_val": pd.DataFrame(
            {
                "text": ["Is the rooftop bar open tonight?"],
                "intent": [""],
                "off_list_kind": ["bar hours"],
            }
        )
    }
    assert synthetic_report(ref, clean)["passed"] is True


def test_report_is_identical_when_run_twice(ref, tmp_path):
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    write_report(synthetic_report(ref, files(ref)), p1)
    write_report(synthetic_report(ref, files(ref)), p2)
    assert p1.read_bytes() == p2.read_bytes()


def test_write_report_keeps_the_bitext_section(ref, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"bitext": {"rows": 1}}))
    write_report(synthetic_report(ref, files(ref)), path)
    sections = json.loads(path.read_text())
    assert sections["bitext"] == {"rows": 1} and "synthetic" in sections


def test_reference_exposes_no_way_to_refit(ref):
    assert not hasattr(ref, "fit_again") and not hasattr(ref.model, "fit")


# --- integration: the real tool on real Bitext ---


@pytest.fixture(scope="module")
def real_ref() -> BitextReference:
    return build_reference(RAW_BITEXT, REPO / "data/processed/bitext_train.csv")


@needs_bitext
def test_real_reference_is_the_25000_cleaned_rows_and_finds_a_bitext_row(real_ref):
    assert len(real_ref.texts) == 25_000 and real_ref.variety_pool.shape[0] == 13_444
    assert len(real_ref.raw_sha256) == 64
    row = check_against_bitext(
        real_ref, pd.DataFrame({"text": [real_ref.texts[0]], "intent": [""]})
    ).iloc[0]
    assert row["score"] == pytest.approx(1.0)


@needs_bitext
def test_padded_bitext_sentence_is_rejected_by_second_pass_only(real_ref):
    # X1: names Bitext never uses lower the plain score, so padded Bitext slips under 0.9.
    df = pd.DataFrame(
        {
            "text": ["I want to cancel my hotel reservation Wojciechowski XQ7731"],
            "intent": ["cancel_hotel_reservation"],
        }
    )
    row = check_against_bitext(real_ref, df).iloc[0]
    assert row["score"] < 0.9 <= row["known_score"]
    assert row["rejected"] and row["second_pass_only"]


@needs_bitext
def test_name_swapped_twins_within_a_file_are_found(real_ref):
    df = pd.DataFrame(
        {
            "text": [
                "can my spaniel Bruno stay with us in room 412",
                "can my spaniel Wojtek stay with us in room 9",
            ],
            "intent": ["bring_pets", "bring_pets"],
        }
    )
    pairs = similar_pairs(real_ref, df)
    assert [(p["line_a"], p["line_b"]) for p in pairs] == [(2, 3)]
    assert pairs[0]["score"] < 0.9 <= pairs[0]["known_score"] and pairs[0]["second_pass_only"]


@needs_bitext
def test_review_band_lists_plain_and_second_pass_scores_between_0_8_and_0_9(real_ref):
    df = pd.DataFrame(
        {
            "text": [
                "i need help cancelling my hotel reservation",  # plain 0.817
                # 0.69 / 0.87
                "I want to cancel the hotel reservation for Kowalczyk Brzęczyszczykiewicz",
                "where do i leave my bags",  # 0.924: rejected
                "where can i leave my bag",  # 0.685: below
                "want to cancel my hotel",  # 0.724: below
                "Is the rooftop bar open to non-residents tonight?",
            ],  # 0.35
            "intent": [""] * 6,
        }
    )
    band = file_report(real_ref, df)["bitext_check"]["closest_bitext_0.8_to_0.9"]
    assert [r["line"] for r in band] == [2, 3]


@needs_bitext
def test_script_twice_gives_identical_report_and_exit_code(tmp_path):
    d = tmp_path / "processed"
    d.mkdir()
    write_csv(
        d / "synthetic_val.csv",
        [
            ("Is the rooftop bar open to non-residents tonight?", ""),
            ("Could we get 2 more nights in room 412, until Sunday?", "change_hotel_reservation"),
        ],
    )
    reports = []
    for name in ("r1.json", "r2.json"):
        out = subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts/03_check_synthetic.py"),
                "--processed-dir",
                str(d),
                "--report",
                str(tmp_path / name),
            ],
            capture_output=True,
            text=True,
        )
        assert out.returncode == 0, out.stdout + out.stderr
        reports.append((tmp_path / name).read_bytes())
    assert reports[0] == reports[1]


@needs_bitext
def test_script_exits_with_error_but_writes_report_on_failure(tmp_path):
    d = tmp_path / "processed"
    d.mkdir()
    raw = pd.read_csv(RAW_BITEXT, usecols=["instruction"], dtype=str, keep_default_na=False)
    write_csv(d / "synthetic_val.csv", [(raw["instruction"][0], "")])
    out = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/03_check_synthetic.py"),
            "--processed-dir",
            str(d),
            "--report",
            str(tmp_path / "r.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 1
    assert json.loads((tmp_path / "r.json").read_text())["synthetic"]["passed"] is False


# --- hand-written review record (blind check, hand review) ---


def review_for(csv_path: Path, agree=49, disagreement_line=2) -> dict:
    import hashlib

    return {
        "file_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "blind_check": {
            "agent": "file-searcher (haiku)",
            "guide": "docs/labelling-guide.md",
            "sample_seed": 42,
            "sample_size": 50,
            "agree": agree,
            "disagreements": [
                {
                    "line": disagreement_line,
                    "claude": "check_in",
                    "blind": "check_out",
                    "settled": "kept",
                }
            ],
        },
        "hand_review": {"read": 14, "rewritten": 3},
    }


def test_review_file_is_loaded_and_copied_into_the_report(ref, tmp_path):
    csv_path = write_csv(tmp_path / "synthetic_val.csv", [("Is the rooftop bar open tonight?", "")])
    review = review_for(csv_path)
    (tmp_path / "r.json").write_text(json.dumps(review))
    loaded = load_review(tmp_path / "r.json", csv_path)
    report = synthetic_report(ref, files(ref), reviews={"synthetic_val": loaded})
    assert report["files"]["synthetic_val"]["review"] == review
    assert "review" not in report["files"]["synthetic_val_probes"]


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["blind_check"].update(agree=50), "agree"),  # 50 + 1 disagreement != 50
        (lambda r: r.pop("hand_review"), "hand_review"),
        (lambda r: r["blind_check"].pop("sample_size"), "sample_size"),
        (lambda r: r["blind_check"].update(agree=-1, sample_size=0), "agree"),
        (lambda r: r["blind_check"]["disagreements"][0].update(line=99), "line 99"),
        (lambda r: r.update(file_sha256="0" * 64), "changed since"),
    ],
)
def test_bad_or_stale_review_is_rejected_naming_the_problem(tmp_path, change, message):
    csv_path = write_csv(tmp_path / "synthetic_val.csv", [("Is the rooftop bar open tonight?", "")])
    review = review_for(csv_path)
    change(review)
    (tmp_path / "r.json").write_text(json.dumps(review))
    with pytest.raises(ValueError, match=message):
        load_review(tmp_path / "r.json", csv_path)


def test_notes_are_stripped_so_kinds_are_not_split_by_spaces(tmp_path):
    s = load_synthetic(
        write_csv(
            tmp_path / "s.csv", [("towels", "", " housekeeping "), ("pillows", "", "housekeeping")]
        )
    )
    assert s["off_list_kind"].tolist() == ["housekeeping", "housekeeping"]


@needs_bitext
def test_script_rejects_a_review_with_no_matching_set(tmp_path):
    d = tmp_path / "processed"
    d.mkdir()
    write_csv(d / "synthetic_val.csv", [("Is the rooftop bar open to non-residents tonight?", "")])
    (d / "synthetic_test_review.json").write_text("{}")
    out = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/03_check_synthetic.py"),
            "--processed-dir",
            str(d),
            "--report",
            str(tmp_path / "r.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 1 and "synthetic_test_review.json" in out.stdout + out.stderr


# --- the committed validation set (M1.2 B2 acceptance) ---

VAL = REPO / "data/processed/synthetic_val.csv"


@needs_bitext
@pytest.mark.skipif(not VAL.exists(), reason="validation set not written yet")
def test_committed_validation_set_meets_b2_acceptance():
    from hotel_router.labels import INTENTS

    val = load_synthetic(VAL)
    probes = load_synthetic(REPO / "data/processed/synthetic_val_probes.csv", probes=True)
    in_list = val[val["intent"] != ""]
    assert len(in_list) == 230 and len(val) - len(in_list) == 50
    assert in_list["intent"].value_counts().to_dict() == {i: 10 for i in INTENTS}
    assert val.loc[val["intent"] == "", "off_list_kind"].nunique() >= 6
    assert 12 <= len(probes) <= 20
    review = load_review(REPO / "data/processed/synthetic_val_review.json", VAL)
    assert review["blind_check"]["sample_size"] >= 50
    report = json.loads((REPO / "results/data_report.json").read_text())["synthetic"]
    assert report["passed"] is True
    f = report["files"]["synthetic_val"]
    assert f["review"] == review
    v = f["variety"]
    assert v["words_min"] < 5 and v["words_max"] > 30 and v["share_with_a_digit"] >= 1 / 3
    assert v["openings_used_more_than_twice"] == {}
    assert (
        v["mean_nearest_neighbour_similarity"]
        < v["bitext_train_mean_nearest_neighbour_similarity"]["min"]
    )


# --- the committed test set (M1.2 B3 acceptance) ---

TEST = REPO / "data/processed/synthetic_test.csv"


@needs_bitext
@pytest.mark.skipif(not TEST.exists(), reason="test set not written yet")
def test_committed_test_set_meets_b3_acceptance():
    from hotel_router.labels import INTENTS

    test = load_synthetic(TEST)
    probes = load_synthetic(REPO / "data/processed/synthetic_test_probes.csv", probes=True)
    in_list = test[test["intent"] != ""]
    assert len(in_list) == 430 and len(test) - len(in_list) == 100
    assert len(probes) == 30
    # 20 in-list per intent, probes included (plan M1.2, option A decided 2026-11-23)
    together = pd.concat([in_list["intent"], probes["intent"]]).value_counts().to_dict()
    assert together == {i: 20 for i in INTENTS}
    test_kinds = set(test.loc[test["intent"] == "", "off_list_kind"])
    val = load_synthetic(VAL)
    assert len(test_kinds) >= 6 and not test_kinds & set(
        val.loc[val["intent"] == "", "off_list_kind"]
    )
    review = load_review(REPO / "data/processed/synthetic_test_review.json", TEST)
    blind = review["blind_check"]
    assert blind["sample_size"] >= 50 and blind["agree"] / blind["sample_size"] >= 0.9
    assert all(d.get("settled") for d in blind["disagreements"])
    assert set(blind["intents_covered"]) == set(
        INTENTS
    )  # B2 fix pack: blind check covers every intent
    off_lines = set(test.loc[test["intent"] == "", "line"])
    look_alikes = review["off_list_look_alikes"][
        "rows"
    ]  # ml-judge B3 finding: off-list must include look-alikes
    assert len(look_alikes) >= 20 and len({r["line"] for r in look_alikes}) == len(look_alikes)
    assert all(r["line"] in off_lines and r["resembles"] in INTENTS for r in look_alikes)
    # probes: each uses its shortcut word with an intent other than the one Bitext ties it to
    # (X1, B5, B8)
    home = {
        "travel": "cancel_hotel_reservation",
        "changed": "cancel_hotel_reservation",
        "dates": "cancel_hotel_reservation",
        "trip": "get_refund",
        "cancelled": "get_refund",
        "delayed": "get_refund",
        "before": "store_luggage",
        "after": "store_luggage",
        "from": "shuttle_service",
        "station": "shuttle_service",
        "airport": "shuttle_service",
        "late": "check_out",
        "understand": "human_agent",
        "someone": "human_agent",
        "lost": "invoices",
        "download": "invoices",
        "clean": "leave_review",
        "pleasant": "leave_review",
        "bed": "change_hotel_reservation",
        "child": "change_hotel_reservation",
        "Madrid": None,
    }
    typos = probes["shortcut"].str.endswith(" (typo)")
    assert typos.sum() >= 5
    for _, p in probes.iterrows():
        word = p["shortcut"].removesuffix(" (typo)")
        assert word.lower() in p["text"].lower(), (p["line"], word)
        if p["shortcut"] in home:
            assert p["intent"] != home[p["shortcut"]], (p["line"], word)
        else:
            assert p["shortcut"].endswith(" (typo)"), (p["line"], p["shortcut"])
    report = json.loads((REPO / "results/data_report.json").read_text())["synthetic"]
    assert report["passed"] is True
    assert all(report["between_files"][k] == [] for k in report["between_files"] if "test" in k)
    f = report["files"]["synthetic_test"]
    assert f["review"] == review
    v = f["variety"]
    assert v["words_min"] < 5 and v["words_max"] > 30 and v["share_with_a_digit"] >= 1 / 3
    assert (
        v["share_over_30_words"] >= 0.05
    )  # B2 review fix pack, applied from the start (audit 2026-11-23)
    assert v["openings_used_more_than_twice"] == {}
    assert (
        v["mean_nearest_neighbour_similarity"]
        < v["bitext_train_mean_nearest_neighbour_similarity"]["min"]
    )
