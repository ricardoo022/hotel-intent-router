"""M3 B2: varied training data (units 1 brief, 3 intake and leakage, 6 blind check)."""

import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import hotel_router.varied as varied_module
from hotel_router.labels import INTENTS
from hotel_router.similarity import THRESHOLD, normalize
from hotel_router.synthetic import BitextReference, _best, _vectors
from hotel_router.varied import (
    BLIND_SIZE,
    HELD_OUT,
    blind_sample,
    build_brief,
    load_held_out,
    load_meta,
    load_written,
    prepare,
    score_blind_check,
    shortcut_words,
    write_outputs,
)

REPO = Path(__file__).resolve().parent.parent
GUIDE = REPO / "docs/labelling-guide.md"
PROBES = REPO / "data/processed/synthetic_val_probes.csv"
VAL = REPO / "data/processed/synthetic_val.csv"
WORD_LIST_TITLE = "## Words that can mislead a router"

FIXTURE_GUIDE = """# Guide
## The 23 intents
| `check_in` | Check in |
## Off-list (not one of the 23)
off-list text
### Variety rules (each batch must cover)
- Length: short to long.
### Checks before a set is accepted
"""


def _fixture_files(folder: Path, shortcuts: list[str], texts: list[str]) -> tuple[Path, Path]:
    guide, probes = folder / "guide.md", folder / "probes.csv"
    guide.write_text(FIXTURE_GUIDE, encoding="utf-8")
    pd.DataFrame({"text": texts, "intent": "check_in", "shortcut": shortcuts}).to_csv(
        probes, index=False
    )
    return guide, probes


def test_real_brief_names_every_intent_shortcut_word_and_the_count():
    brief = build_brief(GUIDE, PROBES)

    assert [i for i in INTENTS if f"`{i}`" not in brief] == []
    # Only the word list counts: words like "after" also occur in the guide text.
    listed = brief.split(WORD_LIST_TITLE)[1].split()
    words = shortcut_words(PROBES)
    assert words
    assert [w for w in words if w not in listed] == []
    assert "exactly 50 messages for each of the 23 intents" in brief


def test_real_brief_holds_no_probe_or_validation_message():
    haystack = f" {normalize(build_brief(GUIDE, PROBES))} "

    for path, min_words in ((PROBES, 1), (VAL, 3)):
        texts = pd.read_csv(path, dtype=str, keep_default_na=False)["text"]
        normalized = [normalize(t) for t in texts]
        # Row positions only: a failure must not print validation text.
        leaked = [
            i + 2
            for i, t in enumerate(normalized)
            if len(t.split()) >= min_words and f" {t} " in haystack
        ]
        assert leaked == [], f"{path.name}: rows found in the brief"


def test_only_shortcut_words_come_from_the_probes_file(tmp_path):
    guide, probes = _fixture_files(
        tmp_path,
        ["chnage (typo)", "late", "late"],
        ["zzsentinel one", "zzsentinel two", "zzsentinel three"],
    )

    brief = build_brief(guide, probes)

    assert "zzsentinel" not in brief
    assert shortcut_words(probes) == ["chnage", "late"]
    assert "(typo)" not in brief

    _, bad = _fixture_files(tmp_path, ["late checkout"], ["x"])
    with pytest.raises(ValueError, match="single word"):
        shortcut_words(bad)


_opened: list[str] | None = None


def _record_open(event: str, args: tuple) -> None:
    if _opened is not None and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        _opened.append(os.fsdecode(args[0]))


sys.addaudithook(_record_open)  # audit hooks cannot be removed; it records only while asked


def test_build_brief_opens_only_the_guide_and_the_probes_file(tmp_path):
    global _opened
    guide, probes = _fixture_files(tmp_path, ["late"], ["x"])
    for decoy in ("synthetic_val.csv", "bitext_train.csv", "notes.md"):
        (tmp_path / decoy).write_text("decoy", encoding="utf-8")

    _opened = []
    try:
        build_brief(guide, probes)
    finally:
        seen, _opened = _opened, None

    root = tmp_path.resolve()
    under_tmp = {Path(p).resolve() for p in seen if Path(p).resolve().is_relative_to(root)}
    assert under_tmp == {guide.resolve(), probes.resolve()}


# --- unit 3: intake and leakage (fixtures only, never a real held-out or Bitext test file) ---

SCRIPT = REPO / "scripts/08_prepare_varied.py"
META = {"model": "other-writer", "version": "1.0", "date": "2026-11-27", "temperature": "default"}
_RNG = random.Random(42)
VOCAB = ["".join(_RNG.choice("abcdefghijklmnop") for _ in range(7)) for _ in range(600)]


def _message(seed: str) -> str:
    return " ".join(random.Random(seed).sample(VOCAB, 7))


# Every vocabulary word twice, so the similarity tool (min_df=2) knows all its n-grams.
REF_TEXTS = [" ".join(VOCAB[i : i + 6]) for i in range(0, len(VOCAB), 6)] * 2
REF_INTENTS = [INTENTS[i % len(INTENTS)] for i in range(len(REF_TEXTS))]


@pytest.fixture(scope="module")
def ref() -> BitextReference:
    return BitextReference.fit(REF_TEXTS, REF_INTENTS)


def _written_rows(per_intent: int = 41, mark: str = "") -> list[tuple[str, str]]:
    return [
        (f"{_message(f'written {intent} {i}')} {mark}".strip(), intent)
        for intent in INTENTS
        for i in range(per_intent)
    ]


def _frame(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["text", "intent"]).assign(line=range(2, len(rows) + 2))


def _held_rows(name: str, mark: str = "") -> list[tuple[str, str]]:
    return [(f"{_message(f'{name} {i}')} {mark}".strip(), "check_in") for i in range(3)]


def _held(extra: dict[str, list[tuple[str, str]]] | None = None, mark: str = ""):
    extra = extra or {}
    return {n: _frame(_held_rows(n, mark) + extra.get(n, [])) for n in HELD_OUT}


def _bitext_train(rows: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    rows = [(_message(f"train {i}"), "check_in") for i in range(5)] + (rows or [])
    return _frame(rows)[["text", "intent"]].assign(tags="BL")


def _prepare(ref, rows, held=None, train=None):
    return prepare(
        ref,
        _frame(rows),
        _bitext_train() if train is None else train,
        _held() if held is None else held,
        writer=META,
        written_sha256="abc",
    )


def test_each_written_input_error_names_the_line_and_never_the_cell(tmp_path):
    cases = [
        ("zzcell,intent\nhello,check_in\n", "line 1"),
        ("text,intent\nhello,check_in\nzzcell\n", "line 3"),
        ("text,intent\n\nhello,check_in\nzzcell,check_in,zzcell\n", "line 4"),
        ("text,intent\n\n", "line 2"),
        ('text,intent\n"two\nlines",check_in\n???,check_in\n', "line 4"),
        ("text,intent\nhello,zzcell\n", "line 2"),
        ("text,intent\nzzcell,\n", "line 2"),
        (f"text,intent\nhello,check_in\n{'z' * 140_000},check_in\n", "line 3"),
    ]
    path = tmp_path / "written.csv"
    for content, line in cases:
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=rf"written\.csv: {line}") as error:
            load_written(path)
        assert "zzcell" not in str(error.value) and "zzzz" not in str(error.value)
        assert error.value.__suppress_context__ or error.value.__context__ is None

    path.write_text('text,intent\n\n"None",check_in\n"a\nb",bring_pets\nNA,check_in\n')
    df = load_written(path)
    assert df.to_dict("list") == {
        "text": ["None", "a\nb", "NA"],
        "intent": ["check_in", "bring_pets", "check_in"],
        "line": [3, 4, 6],
    }


def test_meta_refuses_a_claude_writer_and_a_missing_key(tmp_path):
    path = tmp_path / "writer_meta.json"

    def load(meta):
        path.write_text(json.dumps(meta), encoding="utf-8")
        return load_meta(path)

    assert load(META | {"notes": "extra"}) == META
    assert load(META | {"temperature": 0.7})["temperature"] == 0.7
    for key in ("model", "version"):
        with pytest.raises(ValueError, match="another family"):
            load(META | {key: "some-CLAUDE-5"})
        for bad in ("", "  ", 3):
            with pytest.raises(ValueError, match=key):
                load(META | {key: bad})
    for key in META:
        with pytest.raises(ValueError, match=key):
            load({k: v for k, v in META.items() if k != key})
    for bad in ("hot", True, None):
        with pytest.raises(ValueError, match="temperature"):
            load(META | {"temperature": bad})
    with pytest.raises(ValueError, match="object"):
        load([META])


def test_a_copy_in_any_held_out_file_is_dropped_and_counted(ref):
    rows = _written_rows()
    picked = [41 * i for i in range(7)]  # one per intent, so no intent falls under 40
    planted = {name: [(rows[i][0], "check_in")] for i, name in zip(picked, HELD_OUT, strict=False)}
    planted["synthetic_val"] = [(rows[0][0], "")]  # off-list rows count too
    # A seventh copy, padded with words Bitext never uses: only the known-words score sees it.
    # Same letters as the vocabulary, so the plain score does see their n-grams.
    unused = [
        "".join(random.Random(f"unused {i}").choices("abcdefghijklmnop", k=7)) for i in range(30)
    ]
    assert not set(unused) & set(VOCAB)
    padded = " ".join([rows[picked[6]][0], *unused])
    plain, known = _vectors(ref, [rows[picked[6]][0]])
    padded_plain, padded_known = _vectors(ref, [padded])
    assert _best(plain, padded_plain)[0][0] < THRESHOLD <= _best(known, padded_known)[0][0]
    planted["bitext_test"].append((padded, "check_in"))

    result = _prepare(ref, rows, _held(planted))

    assert result.report["dropped_leakage"] == {n: 2 if n == "bitext_test" else 1 for n in HELD_OUT}
    assert result.report["dropped_leakage_rows"] == 7
    assert result.kept["line"].tolist() == [i + 2 for i in range(len(rows)) if i not in picked]
    assert result.report["rows_kept"] == len(rows) - 7
    assert set(result.report["band_0.8_to_0.9"]) == set(HELD_OUT)
    # One row under two sets: scoring is not sequential.
    twice = {n: [(rows[0][0], "check_in")] for n in ("synthetic_test", "bitext_val")}
    both = _prepare(ref, rows, _held(twice))
    assert both.report["dropped_leakage"] == {n: int(n in twice) for n in HELD_OUT}
    assert both.report["dropped_leakage_rows"] == 1
    assert both.kept["line"].tolist() == list(range(3, len(rows) + 2))
    # A partial copy lands in the band: counted among kept rows, not dropped.
    near = " ".join(rows[0][0].split()[:5])
    score = _best(_vectors(ref, [rows[0][0]])[0], _vectors(ref, [near])[0])[0][0]
    assert 0.8 <= score < THRESHOLD
    report = _prepare(ref, rows, _held({"synthetic_val": [(near, "")]})).report
    assert report["band_0.8_to_0.9"]["synthetic_val"] == {
        "rows": 1,
        "share": round(1 / len(rows), 4),
    }


def test_within_file_near_copy_keeps_the_first_and_cross_intent_duplicate_raises(ref):
    rows = _written_rows()
    first = rows[0][0]

    result = _prepare(ref, rows + [(first.upper() + " !", rows[0][1])])

    assert result.report["dropped_within_file"] == 1
    assert result.kept["line"].tolist() == list(range(2, len(rows) + 2))
    assert result.kept["text"].iloc[0] == first
    assert len(result.kept) == len(rows)

    other = INTENTS[1] if rows[0][1] != INTENTS[1] else INTENTS[2]
    with pytest.raises(ValueError, match=rf"lines 2 and {len(rows) + 2}") as error:
        _prepare(ref, rows + [(f"  {first.upper()}!", other)])
    assert first.split()[0] not in str(error.value).lower()


def test_a_copy_of_a_bitext_train_row_is_kept_and_counted(ref):
    rows = _written_rows()
    train = _bitext_train([(rows[0][0], "bring_pets")])

    report = _prepare(ref, rows, train=train).report

    assert report["rows_kept"] == len(rows)
    assert report["near_bitext_train"] == {
        "at_least_0.9": {"rows": 1, "share": round(1 / len(rows), 4)},
        "band_0.8_to_0.9": {"rows": 0, "share": 0.0},
    }
    assert report["combined_train_rows"] == len(train) + len(rows)


def _write_pairs(path: Path, rows, columns=("text", "intent"), note: str | None = None) -> None:
    df = pd.DataFrame(rows, columns=["text", "intent"])
    if note is not None:
        df[columns[2]] = [note if (columns[2] == "shortcut" or not i) else "" for i in df["intent"]]
    df.to_csv(path, index=False, lineterminator="\n")


def _script_files(root: Path, written, planted=None, mark: str = "") -> list[str]:
    """A whole fixture project for script 08. Returns its arguments."""
    processed = root / "processed"
    processed.mkdir(parents=True)
    _write_pairs(root / "written.csv", written)
    (root / "meta.json").write_text(json.dumps(META), encoding="utf-8")
    pd.DataFrame({"instruction": REF_TEXTS, "intent": REF_INTENTS, "tags": "BL"}).to_csv(
        root / "raw.csv", index=False
    )
    sha = hashlib.sha256((root / "raw.csv").read_bytes()).hexdigest()
    (root / "report.json").write_text(json.dumps({"bitext": {"raw_file_sha256": sha}}))
    _bitext_train().to_csv(processed / "bitext_train.csv", index=False, lineterminator="\n")
    for name in HELD_OUT:
        rows = _held_rows(name, mark) + (planted or {}).get(name, [])
        if name.startswith("bitext"):
            columns, note = ("text", "intent", "tags"), "BL"
        elif name.endswith("probes"):
            columns, note = ("text", "intent", "shortcut"), "late"
        else:
            columns, note = ("text", "intent", "off_list_kind"), "spa"
        _write_pairs(processed / f"{name}.csv", rows, columns, note)
    return [
        f"--written={root / 'written.csv'}",
        f"--meta={root / 'meta.json'}",
        f"--raw={root / 'raw.csv'}",
        f"--processed-dir={processed}",
        f"--report={root / 'report.json'}",
    ]


def _run_script(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_39_kept_rows_for_one_intent_raises_and_writes_nothing(tmp_path):
    rows = _written_rows(40)
    ok = _run_script(_script_files(tmp_path / "ok", rows))
    assert ok.returncode == 0, ok.stderr
    assert "lowest per-intent count: 40" in ok.stdout

    root = tmp_path / "short"
    run = _run_script(_script_files(root, rows[1:]))

    assert run.returncode == 1
    assert f"{rows[0][1]}: 39" in run.stderr and "Traceback" not in run.stderr
    assert "varied" not in json.loads((root / "report.json").read_text())
    assert list((root / "processed").glob("*varied*")) == []

    # Everything dropped (and an intent that is absent): still the minimum message.
    every = {"bitext_val": rows}
    gone = _run_script(_script_files(tmp_path / "gone", rows, every))
    assert gone.returncode == 1 and f"{rows[0][1]}: 0" in gone.stderr


def test_outputs_keep_bitext_rows_first_are_repeatable_and_keep_other_sections(ref, tmp_path):
    rows = _written_rows()
    train = _bitext_train([("None", "check_in"), ('say "hi",\nplease', "bring_pets")])
    train_path = tmp_path / "bitext_train.csv"
    train.to_csv(train_path, index=False, lineterminator="\n")
    report_path = tmp_path / "report.json"
    report_path.write_text('{"bitext": {"rows": 1}, "synthetic": {"passed": true}}')
    # Three rows with one opening: the report may give the count, never the words.
    opening = " ".join(VOCAB[:3])
    for i in range(3):
        rows[i] = (f"{opening} {_message(f'open {i}')}", rows[i][1])

    def run():
        paths = write_outputs(
            _prepare(ref, rows, train=train), train_path, tmp_path / "out", report_path
        )
        return {p.name: p.read_bytes() for p in paths}

    first, second = run(), run()

    assert first == second
    assert set(first) == {"varied_train.csv", "bitext_varied_train.csv", "report.json"}
    assert first["bitext_varied_train.csv"].startswith(train_path.read_bytes())
    read = {"dtype": str, "keep_default_na": False}
    combined = pd.read_csv(tmp_path / "out/bitext_varied_train.csv", **read)
    assert combined.columns.tolist() == ["text", "intent", "tags"]
    added = combined.iloc[len(train) :]
    assert list(zip(added["text"], added["intent"], strict=True)) == rows
    assert set(added["tags"]) == {""}
    varied = pd.read_csv(tmp_path / "out/varied_train.csv", **read)
    assert varied.columns.tolist() == ["text", "intent"]
    assert list(varied.itertuples(index=False, name=None)) == rows

    sections = json.loads(report_path.read_text())
    assert sections["bitext"] == {"rows": 1} and sections["synthetic"] == {"passed": True}
    report = sections["varied"]
    assert report["writer"] == META and report["written_sha256"] == "abc"
    assert report["rows_written"] == report["rows_kept"] == len(rows)
    assert report["per_intent_written"] == report["per_intent_kept"] == {i: 41 for i in INTENTS}
    assert report["combined_train_rows"] == len(combined)
    assert report["variety"]["openings_used_more_than_twice"] == 1
    assert opening not in json.dumps(report)
    assert first["report.json"].decode() == (
        json.dumps(sections, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def test_script_never_prints_text_and_no_held_out_text_reaches_an_output(tmp_path):
    held, mine = "qqheldsentinel", "zzwrittensentinel"
    rows = _written_rows(41, mine)
    # Row 1 plus a held-out-only word: dropped by the known-words score.
    planted = {n: [] for n in HELD_OUT}
    planted["synthetic_test"] = [(f"{rows[0][0].removesuffix(mine)} {held}", "check_in")]
    rows.append(rows[1])  # a within-file copy
    args = _script_files(tmp_path / "ok", rows, planted, held)

    run = _run_script(args)

    assert run.returncode == 0, "script failed"
    printed = run.stdout + run.stderr
    assert held not in printed and mine not in printed
    assert f"rows written: {len(rows)}, kept: {len(rows) - 2}" in run.stdout
    assert "dropped within file: 1\n" in run.stdout
    assert "dropped, synthetic_test: 1\n" in run.stdout
    root = tmp_path / "ok"
    report_text = (root / "report.json").read_text()
    sha = hashlib.sha256((root / "written.csv").read_bytes()).hexdigest()
    assert json.loads(report_text)["varied"]["written_sha256"] == sha
    outputs = [report_text] + [p.read_text() for p in (root / "processed").glob("*varied*")]
    assert len(outputs) == 3
    assert all(held not in o for o in outputs)
    assert mine not in report_text

    # An unexpected error: its type only.
    unexpected = _run_script([a for a in args if not a.startswith("--raw")] + [f"--raw={root}/no"])
    assert unexpected.returncode == 1
    assert unexpected.stderr == "unexpected error: FileNotFoundError\n"

    # Broken held-out files: a bad intent cell, and a missing header (first row = "header").
    for bad in (f"text,intent,off_list_kind\nx,{held},\n", f"{held},check_in,spa\n"):
        (root / "processed/synthetic_test.csv").write_text(bad)
        failed = _run_script(args)
        assert failed.returncode == 1
        assert "synthetic_test.csv: could not load (ValueError)" in failed.stderr
        assert held not in failed.stdout + failed.stderr and "Traceback" not in failed.stderr
        with pytest.raises(ValueError) as error:
            load_held_out(root / "processed")
        assert error.value.__suppress_context__


def _keys_and_values(node):
    """Every (key, value) pair at any depth of a JSON object."""
    for key, value in node.items():
        yield key, value
        if isinstance(value, dict):
            yield from _keys_and_values(value)


def test_script_stdout_and_report_hold_no_dropped_line_numbers(tmp_path):
    rows = _written_rows()
    # One row under two held-out sets, one under a third, and a within-file copy.
    planted = {
        "synthetic_val": [(rows[0][0], "check_in")],
        "synthetic_test": [(rows[0][0], "check_in")],
        "bitext_test": [(rows[41][0], "check_in")],
    }
    root = tmp_path / "ok"

    run = _run_script(_script_files(root, rows + [rows[1]], planted))

    assert run.returncode == 0, "script failed"
    dropped = [line for line in run.stdout.splitlines() if "dropped" in line]
    assert dropped == [
        "dropped within file: 1",
        *(f"dropped, {name}: {int(name in planted)}" for name in HELD_OUT),
        "dropped by the leakage check, unique rows: 2",
    ]
    # "wrote <path>" lines hold a path, which could contain anything.
    printed = [line for line in run.stdout.splitlines() if not line.startswith("wrote ")]
    assert not re.search(r"\blines?\b", "\n".join(printed))

    report = json.loads((root / "report.json").read_text())["varied"]
    counted = ("dropped_within_file", "dropped_leakage", "dropped_leakage_rows")
    assert {k: v for k, v in report.items() if k in counted} == {
        "dropped_within_file": 1,
        "dropped_leakage": {name: int(name in planted) for name in HELD_OUT},
        "dropped_leakage_rows": 2,
    }
    # No list at any depth, so no field can enumerate rows; no key that names a line.
    pairs = list(_keys_and_values(report))
    assert [k for k, v in pairs if isinstance(v, list)] == []
    assert [k for k, _ in pairs if "line" in k] == []


def test_rows_caught_only_by_the_known_words_score_are_counted(ref):
    rows = _written_rows()
    letters = "abcdefghijklmnop"
    unused = ["".join(random.Random(f"unused {i}").choices(letters, k=7)) for i in range(30)]
    assert not set(unused) & set(VOCAB)

    def padded(row: int, extra: int) -> str:
        return " ".join([rows[row][0], *unused[:extra]])

    def plain_score(row: int, held: str) -> float:
        return float(_best(_vectors(ref, [rows[row][0]])[0], _vectors(ref, [held])[0])[0][0])

    # Rows 0 and 41: padded copies only. Row 82: padded in one set, an exact copy in another.
    planted = {
        "bitext_test": [(padded(0, 30), "check_in"), (padded(41, 20), "check_in")],
        "bitext_val": [(padded(82, 30), "check_in")],
        "synthetic_val": [(rows[82][0], "check_in")],
    }
    rows[41] = (f"{rows[41][0]} {unused[-1]}", rows[41][1])  # a word the count leaves out
    held = _held(planted)

    report = _prepare(ref, rows, held).report

    assert report["dropped_leakage"]["bitext_test"] == 2
    assert report["dropped_leakage_rows"] == 3
    only = {name: {"rows": 0} for name in HELD_OUT}
    only |= {"bitext_test": {"rows": 2}, "bitext_val": {"rows": 1}}
    assert report["dropped_known_words_only"] == only
    every_held = [t for frame in held.values() for t in frame["text"]]
    highest = [max(plain_score(row, t) for t in every_held) for row in (0, 41)]
    assert max(highest) < THRESHOLD
    words = [len([w for w in rows[row][0].split() if w in VOCAB]) for row in (0, 41)]
    assert words == [7, 7]
    assert report["dropped_known_words_only_summary"] == {
        "rows": 2,
        "median_known_words": 7.0,
        "median_highest_plain_score": round(sum(highest) / 2, 4),
    }


def test_no_row_caught_only_by_known_words_gives_null_medians(ref):
    rows = _written_rows()

    report = _prepare(ref, rows, _held({"synthetic_val": [(rows[0][0], "")]})).report

    assert report["dropped_known_words_only"] == {name: {"rows": 0} for name in HELD_OUT}
    assert report["dropped_known_words_only_summary"] == {
        "rows": 0,
        "median_known_words": None,
        "median_highest_plain_score": None,
    }


@pytest.mark.parametrize("which", ["plain", "known-words"])
def test_a_score_of_exactly_the_threshold_is_dropped(ref, monkeypatch, which):
    """_best is called twice per held-out set: the plain score, then the known-words score."""
    calls = []

    def exact(queries, refs):
        scores = np.zeros(queries.shape[0])
        if len(calls) == (0 if which == "plain" else 1):
            scores[0] = THRESHOLD
        calls.append(1)
        return scores, np.zeros(queries.shape[0], dtype=int)

    monkeypatch.setattr(varied_module, "_best", exact)

    result = _prepare(ref, _written_rows())

    assert result.report["dropped_leakage"] == {n: int(n == HELD_OUT[0]) for n in HELD_OUT}
    assert result.report["dropped_leakage_rows"] == 1
    assert result.kept["line"].iloc[0] == 3


@pytest.mark.parametrize("report", [None, "{}", '{"bitext": {}}', "other hash"])
def test_script_stops_unless_the_raw_file_is_the_one_in_the_report(tmp_path, report):
    root = tmp_path / "raw"
    args = _script_files(root, _written_rows())
    path = root / "report.json"
    if report is None:
        path.unlink()
    elif report == "other hash":
        path.write_text(json.dumps({"bitext": {"raw_file_sha256": "0" * 64}}))
    else:
        path.write_text(report)
    before = path.read_bytes() if path.exists() else None

    run = _run_script(args)

    assert run.returncode == 1
    assert "raw" in run.stderr and "Traceback" not in run.stderr
    assert "unexpected" not in run.stderr
    assert (path.read_bytes() if path.exists() else None) == before
    assert list((root / "processed").glob("*varied*")) == []


def test_script_records_the_raw_file_hash(tmp_path):
    root = tmp_path / "ok"

    run = _run_script(_script_files(root, _written_rows()))

    assert run.returncode == 0, run.stderr
    sha = hashlib.sha256((root / "raw.csv").read_bytes()).hexdigest()
    assert json.loads((root / "report.json").read_text())["varied"]["raw_bitext_sha256"] == sha


def test_the_report_is_read_and_written_as_utf8(ref, tmp_path, monkeypatch):
    report_path = tmp_path / "report.json"
    report_path.write_text('{"bitext": {"raw_file_sha256": "x"}}', encoding="utf-8")
    train_path = tmp_path / "bitext_train.csv"
    _bitext_train().to_csv(train_path, index=False, lineterminator="\n")
    raw = tmp_path / "raw.csv"
    raw.write_bytes(b"")
    result = _prepare(ref, _written_rows())
    used = []

    def spy(name):
        original = getattr(Path, name)

        def wrapped(self, *args, **kwargs):
            if self == report_path:
                used.append((name, kwargs.get("encoding")))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, name, wrapped)

    spy("read_text")
    spy("write_text")
    write_outputs(result, train_path, tmp_path / "out", report_path)
    with pytest.raises(ValueError):
        varied_module.check_raw_bitext(raw, report_path)

    assert used == [("read_text", "utf-8"), ("write_text", "utf-8"), ("read_text", "utf-8")]


# --- unit 6: blind label check ---

SECRET = "zebrasecret"
BLIND_SCRIPT = REPO / "scripts/09_blind_check.py"


def _kept(rows: int = 120) -> pd.DataFrame:
    """Like load_written(varied_train.csv): the header is line 1."""
    return pd.DataFrame(
        {
            "text": [f"{SECRET} message {n}" for n in range(rows)],
            "intent": [INTENTS[n % len(INTENTS)] for n in range(rows)],
            "line": range(2, rows + 2),
        }
    )


def _right_labels(sample: pd.DataFrame) -> pd.DataFrame:
    return sample[["id", "intent"]].astype(str).reset_index(drop=True)


def _other_intent(intent: str) -> str:
    return next(i for i in INTENTS if i != intent)


def test_blind_sample_is_repeatable_in_id_order_without_replacement():
    kept = _kept()

    sample = blind_sample(kept)

    assert list(sample.columns) == ["id", "text", "intent"]
    assert len(sample) == BLIND_SIZE == 50
    assert sample["id"].is_unique and sample["id"].is_monotonic_increasing
    by_line = kept.set_index("line")
    assert list(sample["text"]) == list(by_line.loc[sample["id"], "text"])
    assert list(sample["intent"]) == list(by_line.loc[sample["id"], "intent"])
    pd.testing.assert_frame_equal(sample, blind_sample(kept))
    assert list(blind_sample(kept, seed=1)["id"]) != list(sample["id"])


def test_blind_sample_refuses_too_few_rows():
    assert len(blind_sample(_kept(50))) == 50
    with pytest.raises(ValueError, match="49 rows"):
        blind_sample(_kept(49))


def _with_ids(labels: pd.DataFrame, case: str, ids: list[str]) -> pd.DataFrame:
    if case == "missing":
        return labels.iloc[1:]
    extra = labels.iloc[[0]].assign(id="9999" if case == "extra" else ids[0])
    return pd.concat([labels, extra], ignore_index=True)


@pytest.mark.parametrize("case", ["missing", "extra", "repeated"])
def test_labels_with_bad_ids_raise_naming_the_id(case):
    sample = blind_sample(_kept())
    labels = _right_labels(sample)
    first = labels["id"].iloc[0]

    with pytest.raises(ValueError) as error:
        score_blind_check(sample, _with_ids(labels, case, list(labels["id"])))

    named = "9999" if case == "extra" else first
    assert f"{case} ids: {named}" in str(error.value)
    assert SECRET not in str(error.value)


@pytest.mark.parametrize("column", ["id", "intent"])
def test_a_message_in_a_labels_cell_raises_without_quoting_it(column):
    sample = blind_sample(_kept())
    labels = _right_labels(sample)
    labels.loc[3, column] = f"{SECRET} message"

    with pytest.raises(ValueError) as error:
        score_blind_check(sample, labels)

    assert SECRET not in str(error.value)
    where = "labels row 4" if column == "id" else f"ids {labels.loc[3, 'id']}"
    assert where in str(error.value)


def test_labels_with_other_columns_raise_without_quoting_them():
    sample = blind_sample(_kept())

    with pytest.raises(ValueError, match="columns must be exactly id,intent") as error:
        score_blind_check(sample, sample[["id", "text", "intent"]])

    assert SECRET not in str(error.value)


def test_one_planted_wrong_label_is_listed_and_the_record_holds_no_text():
    sample = blind_sample(_kept())
    labels = _right_labels(sample)
    line, writer = int(sample["id"].iloc[7]), sample["intent"].iloc[7]
    labels.loc[7, "intent"] = _other_intent(writer)
    before = sample.copy()

    record = score_blind_check(sample, labels.iloc[::-1])  # label order does not matter

    assert record == {
        "seed": 42,
        "sample_size": 50,
        "agree": 49,
        "disagreements": [
            {"line": line, "writer_intent": writer, "checker_intent": _other_intent(writer)}
        ],
    }
    assert SECRET not in json.dumps(record)
    pd.testing.assert_frame_equal(sample, before)


def _blind_script(*args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(BLIND_SCRIPT), *map(str, args)], capture_output=True, text=True
    )


def _varied_file(folder: Path) -> Path:
    path = folder / "varied_train.csv"
    _kept()[["text", "intent"]].to_csv(path, index=False, lineterminator="\n")
    return path


def test_script_sample_writes_id_and_text_only_the_same_twice_and_keeps_old_files(tmp_path):
    varied = _varied_file(tmp_path)
    first, second = tmp_path / "a" / "blind.csv", tmp_path / "blind2.csv"

    runs = [_blind_script("sample", "--varied", varied, "--out", out) for out in (first, second)]

    assert [r.returncode for r in runs] == [0, 0], runs[0].stderr
    assert first.read_bytes() == second.read_bytes()
    assert b"\r" not in first.read_bytes()
    blind = pd.read_csv(first)
    assert list(blind.columns) == ["id", "text"]
    assert list(blind["id"]) == list(blind_sample(_kept())["id"])
    assert SECRET not in runs[0].stdout + runs[0].stderr

    first.write_text("keep me")
    again = _blind_script("sample", "--varied", varied, "--out", first)

    assert again.returncode == 1
    assert "already exists" in again.stderr
    assert first.read_text() == "keep me"


def test_script_score_writes_the_record_prints_counts_and_edits_nothing(tmp_path):
    varied = _varied_file(tmp_path)
    original = varied.read_bytes()
    sample = blind_sample(_kept())
    labels = _right_labels(sample)
    labels.loc[0, "intent"] = _other_intent(labels.loc[0, "intent"])
    labels_path, record_path = tmp_path / "labels.csv", tmp_path / "out" / "blind_check.json"
    labels.to_csv(labels_path, index=False)

    # Shuffled: the kept labels file is sorted by id, whatever order the checker used.
    labels.iloc[::-1].to_csv(labels_path, index=False)
    kept_labels = tmp_path / "out" / "labels_kept.csv"

    run = _blind_script(
        "score", "--varied", varied, "--labels", labels_path, "--record", record_path,
        "--checker", "some checker", "--labels-out", kept_labels,
    )  # fmt: skip

    assert run.returncode == 0, run.stderr
    assert kept_labels.read_bytes() == labels.to_csv(index=False, lineterminator="\n").encode()
    assert "agree: 49/50" in run.stdout
    assert "disagreements: 1" in run.stdout
    record = json.loads(record_path.read_text())
    assert record["file_sha256"] == hashlib.sha256(original).hexdigest()
    assert record["agree"] == 49
    assert record["checker"] == "some checker"
    assert record["labels_sha256"] == hashlib.sha256(kept_labels.read_bytes()).hexdigest()
    assert [d["line"] for d in record["disagreements"]] == [int(sample["id"].iloc[0])]
    assert SECRET not in record_path.read_text() + run.stdout + run.stderr
    assert varied.read_bytes() == original


@pytest.mark.parametrize("bad", ["intent", "unreadable"])
def test_script_errors_print_no_text_or_traceback_and_write_no_record(tmp_path, bad):
    varied = _varied_file(tmp_path)
    labels_path, record_path = tmp_path / "labels.csv", tmp_path / "blind_check.json"
    if bad == "intent":
        labels = _right_labels(blind_sample(_kept()))
        labels.loc[0, "intent"] = SECRET
        labels.to_csv(labels_path, index=False)
    else:  # pandas' own error, not a ValueError we wrote
        labels_path = tmp_path / "no_such_labels.csv"

    kept_labels = tmp_path / "labels_kept.csv"

    run = _blind_script(
        "score", "--varied", varied, "--labels", labels_path, "--record", record_path,
        "--checker", "some checker", "--labels-out", kept_labels,
    )  # fmt: skip

    assert run.returncode == 1
    assert not kept_labels.exists()
    assert ("for ids" if bad == "intent" else "FileNotFoundError") in run.stderr
    assert "Traceback" not in run.stderr
    assert SECRET not in run.stdout + run.stderr
    assert not record_path.exists()


def test_script_score_without_a_checker_exits_2_and_writes_nothing(tmp_path):
    varied = _varied_file(tmp_path)
    labels_path = tmp_path / "labels.csv"
    _right_labels(blind_sample(_kept())).to_csv(labels_path, index=False)
    outputs = [tmp_path / "blind_check.json", tmp_path / "labels_kept.csv"]

    run = _blind_script(
        "score", "--varied", varied, "--labels", labels_path,
        "--record", outputs[0], "--labels-out", outputs[1],
    )  # fmt: skip

    assert run.returncode == 2
    assert "--checker" in run.stderr
    assert not any(path.exists() for path in outputs)
