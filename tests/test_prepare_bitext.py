"""B4: preparation script, CSVs and the `bitext` section of the data report."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.bitext import PreparedBitext, bitext_report, prepare, write_outputs

REPO = Path(__file__).resolve().parent.parent
RAW_BITEXT = REPO / "data/raw/bitext/bitext_hospitality.csv"
needs_bitext = pytest.mark.skipif(not RAW_BITEXT.exists(), reason="raw Bitext not downloaded")


def tiny(worst: float) -> PreparedBitext:
    df = pd.DataFrame(
        {"text": ["a b c", "d e f"], "intent": ["check_in", "check_out"], "tags": ["B", "Z"]}
    )
    return PreparedBitext(
        df,
        df,
        0,
        None,
        df,
        df.iloc[:1],
        df.iloc[1:],
        df.iloc[1:],
        {("train", "val"): 0.5, ("train", "test"): worst, ("val", "test"): 0.5},
    )


# --- writing, unit ---


def test_csvs_have_exactly_text_intent_tags(tmp_path):
    write_outputs(tiny(0.5), {"x": 1}, tmp_path / "processed", tmp_path / "report.json")
    for part in ("train", "val", "test"):
        header = (tmp_path / "processed" / f"bitext_{part}.csv").read_text().splitlines()[0]
        assert header == "text,intent,tags"


@pytest.mark.parametrize("worst", [0.9, 0.95, float("nan")])
def test_leakage_at_0_9_or_not_a_number_stops_and_writes_nothing(tmp_path, worst):
    # nan sits in the middle pair: max() would skip it
    with pytest.raises(ValueError, match="0.9"):
        write_outputs(tiny(worst), {"x": 1}, tmp_path / "processed", tmp_path / "report.json")
    assert not (tmp_path / "processed").exists()
    assert not (tmp_path / "report.json").exists()


def test_report_keeps_other_sections(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"synthetic": {"n": 3}}))
    write_outputs(tiny(0.5), {"x": 1}, tmp_path / "processed", report)
    assert json.loads(report.read_text()) == {"bitext": {"x": 1}, "synthetic": {"n": 3}}


# --- the report, on the real file ---


@pytest.fixture(scope="module")
def report():
    return bitext_report(prepare(RAW_BITEXT))


@needs_bitext
def test_report_rows_at_each_step(report):
    assert report["rows"] == {
        "raw": 25_000,
        "after_template_fixes": 25_000,
        "after_near_copy_removal": 16_805,
        "train": 13_444,
        "val": 1_680,
        "test": 1_681,
    }
    assert report["removed"] == {"template_fixes_rows_changed": 105, "near_copy_removal": 8_195}


@needs_bitext
def test_report_rows_per_intent_per_part_add_up(report):
    per = report["rows_per_intent"]
    assert set(per) == {"train", "val", "test"}
    assert all(len(v) == 23 for v in per.values())
    assert sum(sum(v.values()) for v in per.values()) == 16_805


@needs_bitext
def test_merged_change_intent_holds_the_old_add_and_change_rows(report):
    # M1.2 E1: add_night merged into change (was add 578/72/73 + change 554/69/70);
    # 0 extra near-copies removed
    per = report["rows_per_intent"]
    assert [per[p]["change_hotel_reservation"] for p in ("train", "val", "test")] == [
        1_133,
        141,
        142,
    ]
    assert "add_to_reservation" not in per["train"]


@needs_bitext
def test_report_settings_and_versions(report):
    assert report["threshold"] == 0.9 and report["seed"] == 42
    assert set(report["versions"]) == {"python", "pandas", "scikit-learn", "numpy", "scipy"}


@needs_bitext
def test_report_records_the_raw_file_fingerprint(report):
    assert report["raw_file_sha256"] == hashlib.sha256(RAW_BITEXT.read_bytes()).hexdigest()


@needs_bitext
def test_report_leakage(report):
    between = report["highest_same_intent_similarity_between_parts"]
    assert set(between) == {"train-val", "train-test", "val-test"}
    assert max(between.values()) < 0.9
    shares = report["test_share_with_same_intent_train_message_at_least"]
    assert shares["our_split"]["0.9"] == 0.0
    assert shares["random_split"]["0.9"] > 0.4
    assert set(shares["our_split"]) == {"0.9", "0.85", "0.8"}


@needs_bitext
def test_report_tag_shares_before_and_after(report):
    z = report["tag_share"]["Z"]
    assert round(z["raw"], 3) == 0.506 and round(z["after_near_copy_removal"], 3) == 0.626


# --- the script, end to end ---


def run_script(out: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/02_prepare_bitext.py"),
            "--processed-dir",
            str(out / "processed"),
            "--report",
            str(out / "report.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@needs_bitext
def test_two_runs_give_byte_identical_files(tmp_path):
    run_script(tmp_path / "a")
    run_script(tmp_path / "b")
    for name in (
        "processed/bitext_train.csv",
        "processed/bitext_val.csv",
        "processed/bitext_test.csv",
        "report.json",
    ):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


@needs_bitext
def test_committed_outputs_match_what_the_script_produces_now(tmp_path):
    # M2/M3 read the committed files: they must not go stale after a code change
    run_script(tmp_path)
    for part in ("train", "val", "test"):
        name = f"bitext_{part}.csv"
        assert (tmp_path / "processed" / name).read_bytes() == (
            REPO / "data/processed" / name
        ).read_bytes(), name
    fresh = json.loads((tmp_path / "report.json").read_text())["bitext"]
    committed = json.loads((REPO / "results/data_report.json").read_text())["bitext"]
    fresh.pop("versions"), committed.pop("versions")  # environment-specific
    assert fresh == committed
