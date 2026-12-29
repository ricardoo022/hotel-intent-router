"""Varied training data written by a non-Claude model (plan M3 B2).

Writer brief: built from two files only, the labelling guide (intent definitions
and variety rules) and the `shortcut` column of the validation probes. No
validation or test message may reach the writer.

Intake: check the written file, drop near copies within it, then drop every row
that is >= 0.9 similar (plain or known-words score) to any validation or test
message, with the one similarity tool fitted on Bitext. A dropped row can be a
near copy of a held-out message, so nothing identifies dropped rows: the report
holds only counts of them. Input-check errors name file and line (they run before
any held-out comparison). No error or report field carries message text.

Blind label check: a seeded sample of the kept rows is labelled again by a checker
who sees only id and text; the record lists disagreements by line, with no text.
"""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hotel_router.bitext import SEED, remove_near_copies
from hotel_router.labels import INTENTS
from hotel_router.similarity import THRESHOLD, normalize
from hotel_router.synthetic import (
    REVIEW_BAND,
    BitextReference,
    _best,
    _lines,
    _vectors,
    known_words_only,
    load_synthetic,
    variety,
)

PER_INTENT = 50
_TYPO_MARK = " (typo)"
BLIND_SIZE = 50


# --- writer brief ---


def _section(lines: list[str], start: str, end: str | None) -> str:
    """From the heading starting with `start` up to the one starting with `end` (None: any)."""
    first = next((i for i, line in enumerate(lines) if line.startswith(start)), None)
    if first is None:
        raise ValueError(f"guide: missing heading {start!r}")
    for i in range(first + 1, len(lines)):
        if lines[i].startswith(end or "#"):
            return "\n".join(lines[first:i]).strip()
    raise ValueError(f"guide: missing heading {end or 'after ' + start!r}")


def guide_sections(guide_text: str) -> str:
    """The intent definitions and the variety rules, nothing else from the guide."""
    lines = guide_text.splitlines()
    return "\n\n".join(
        [
            _section(lines, "## The 23 intents", "## Off-list"),
            _section(lines, "### Variety rules", None),
        ]
    )


def shortcut_words(probes_path: str | Path) -> list[str]:
    """The words the probes test. Reads only the `shortcut` column, never the messages."""
    column = pd.read_csv(probes_path, usecols=["shortcut"], dtype=str, keep_default_na=False)
    words = {value.removesuffix(_TYPO_MARK) for value in column["shortcut"]}
    if any(len(w.split()) != 1 or w != w.strip() for w in words):
        raise ValueError(f"{probes_path}: every shortcut must be a single word")
    return sorted(words)


def build_brief(guide_path: str | Path, probes_path: str | Path) -> str:
    """The whole text handed to the writer model."""
    sections = guide_sections(Path(guide_path).read_text(encoding="utf-8"))
    words = shortcut_words(probes_path)
    instructions = f"""# Writing task

You are writing training messages for a router that reads what hotel guests send.

- Write exactly {PER_INTENT} messages for each of the {len(INTENTS)} intents below \
({PER_INTENT * len(INTENTS):,} in total).
- Every message is a hotel guest message with exactly one of those intents.
- Do not write off-list messages (anything that is not one of the {len(INTENTS)} intents).
- Return a CSV with the header `text,intent`. Put every text in double quotes.
- Follow the variety rules.
- Do not copy the examples in the tables.
- The words listed at the end can mislead a router. Use each one naturally in messages of
  several different intents, whichever intent the message really has."""
    word_list = "## Words that can mislead a router\n\n" + "\n".join(f"- {w}" for w in words)
    return "\n\n".join([instructions, sections, word_list]) + "\n"


# --- intake: input checks ---

COLUMNS = ("text", "intent")
MIN_PER_INTENT = 40
META_KEYS = ("model", "version", "date", "temperature")
HELD_OUT = (
    "synthetic_val",
    "synthetic_val_probes",
    "synthetic_test",
    "synthetic_test_probes",
    "bitext_val",
    "bitext_test",
)


def load_written(path: str | Path) -> pd.DataFrame:
    """The writer's CSV -> text, intent, line (physical line where the row starts).

    Errors name the file and line, never a cell: a dropped row may copy a test message.
    """
    rows = []
    start = 1
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            if tuple(next(reader, ())) != COLUMNS:
                raise ValueError(f"{path}: line 1: header must be exactly {','.join(COLUMNS)}")
            start = reader.line_num + 1
            for row in reader:
                if row:  # csv yields [] for a blank line: skip it
                    if len(row) != len(COLUMNS):
                        raise ValueError(f"{path}: line {start}: expected 2 fields, got {len(row)}")
                    rows.append((*row, start))
                start = reader.line_num + 1
    except csv.Error:
        raise ValueError(f"{path}: line {start}: not readable as CSV") from None
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not valid UTF-8") from None
    if not rows:
        raise ValueError(f"{path}: line 2: no rows")
    for text, intent, line in rows:
        if not normalize(text):
            raise ValueError(f"{path}: line {line}: empty message (no letters or digits)")
        if intent not in INTENTS:
            raise ValueError(f"{path}: line {line}: intent is not one of the {len(INTENTS)}")
    return pd.DataFrame(rows, columns=[*COLUMNS, "line"])


def load_meta(path: str | Path) -> dict:
    """Who wrote the file. Returns only META_KEYS; the writer must not be a Claude model."""
    try:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: line {e.lineno}: not valid JSON") from None
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: must be a JSON object")
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    for key in ("model", "version"):
        if not isinstance(meta[key], str) or not meta[key].strip():
            raise ValueError(f"{path}: {key} must be a non-empty string")
        if "claude" in meta[key].lower():
            raise ValueError(f"{path}: {key} is a Claude model; the writer must be another family")
    t = meta["temperature"]
    if t != "default" and (isinstance(t, bool) or not isinstance(t, (int, float))):
        raise ValueError(f'{path}: temperature must be a number or "default"')
    return {k: meta[k] for k in META_KEYS}


def load_held_out(processed_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Every validation and test file. A failure names only the file and the error type."""
    held_out = {}
    for name in HELD_OUT:
        path = Path(processed_dir) / f"{name}.csv"
        try:
            if name.startswith("synthetic"):
                df = load_synthetic(path, probes=name.endswith("_probes"))
            else:
                df = pd.read_csv(path, dtype=str, keep_default_na=False)
                if not set(COLUMNS) <= set(df.columns) or df.empty:
                    raise ValueError("no text and intent rows")  # nothing would be checked
        except Exception as e:
            # `from None`: the loader's message can quote cells.
            raise ValueError(f"{path}: could not load ({type(e).__name__})") from None
        held_out[name] = df
    return held_out


def _read_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_raw_bitext(raw_path: str | Path, report_path: str | Path) -> None:
    """The raw Bitext file must be the one the report was built from (spec unit 5)."""
    report_path = Path(report_path)
    try:
        wanted = _read_report(report_path)["bitext"]["raw_file_sha256"]
    except (FileNotFoundError, KeyError, TypeError):
        raise ValueError(
            f"{report_path}: no bitext.raw_file_sha256 to check the raw file against"
        ) from None
    if hashlib.sha256(Path(raw_path).read_bytes()).hexdigest() != wanted:
        raise ValueError(f"{raw_path}: sha256 differs from the raw Bitext file in {report_path}")


# --- intake: leakage ---


@dataclass(frozen=True)
class PreparedVaried:
    kept: pd.DataFrame  # text, intent, line; file order
    report: dict


def _check_one_intent_per_text(written: pd.DataFrame) -> None:
    seen: dict[str, tuple[str, int]] = {}
    for text, intent, line in zip(written["text"], written["intent"], _lines(written), strict=True):
        first_intent, first_line = seen.setdefault(normalize(text), (intent, line))
        if intent != first_intent:
            raise ValueError(
                f"written file: lines {first_line} and {line}: same text under two intents"
            )


def _per_intent(df: pd.DataFrame) -> dict[str, int]:
    counts = df["intent"].value_counts()
    return {intent: int(counts.get(intent, 0)) for intent in INTENTS}


def _count_share(mask: np.ndarray) -> dict:
    return {"rows": int(mask.sum()), "share": round(float(mask.mean()), 4)}


def _known_only_summary(ref: BitextReference, texts: pd.Series, plain: np.ndarray) -> dict:
    """Over rows dropped with no plain score >= THRESHOLD; `plain` is each one's highest."""
    words = [len(known_words_only(t, ref.known_words).split()) for t in texts]
    return {
        "rows": len(words),
        "median_known_words": float(np.median(words)) if words else None,
        "median_highest_plain_score": round(float(np.median(plain)), 4) if words else None,
    }


def _in_band(top: np.ndarray) -> np.ndarray:
    low, high = REVIEW_BAND
    return (top >= low) & (top < high)


def prepare(
    ref: BitextReference,
    written: pd.DataFrame,
    bitext_train: pd.DataFrame,
    held_out: dict[str, pd.DataFrame],
    *,
    writer: dict,
    written_sha256: str,
) -> PreparedVaried:
    """All intake checks on loaded rows. Writes nothing."""
    _check_one_intent_per_text(written)
    unique = remove_near_copies(written, ref.model)

    plain, known = _vectors(ref, unique["text"])
    leaked = np.zeros(len(unique), dtype=bool)
    dropped, top_score, known_alone = {}, {}, {}
    highest_plain = np.zeros(len(unique))  # per row, over every held-out set
    for name in HELD_OUT:  # every set scores every row: a row can be listed under several
        held_plain, held_known = _vectors(ref, held_out[name]["text"])
        score, _ = _best(plain, held_plain)
        known_score, _ = _best(known, held_known)
        hit = (score >= THRESHOLD) | (known_score >= THRESHOLD)
        leaked |= hit
        dropped[name] = int(hit.sum())  # a count only: lines would point at held-out copies
        top_score[name] = np.maximum(score, known_score)
        known_alone[name] = {"rows": int((hit & (score < THRESHOLD)).sum())}
        highest_plain = np.maximum(highest_plain, score)
    kept = unique[~leaked]
    only_known = leaked & (highest_plain < THRESHOLD)

    per_intent = _per_intent(kept)
    short = {i: n for i, n in per_intent.items() if n < MIN_PER_INTENT}
    if short:
        listed = ", ".join(f"{i}: {n}" for i, n in short.items())
        raise ValueError(f"fewer than {MIN_PER_INTENT} kept rows, nothing written: {listed}")

    train_plain, train_known = _vectors(ref, bitext_train["text"])
    to_train = np.maximum(
        _best(plain[~leaked], train_plain)[0], _best(known[~leaked], train_known)[0]
    )
    spread = variety(ref, kept)  # kept rows only
    # The openings are message fragments: the report gets only how many there are.
    spread["openings_used_more_than_twice"] = len(spread["openings_used_more_than_twice"])
    report = {
        "writer": writer,
        "written_sha256": written_sha256,
        "raw_bitext_sha256": ref.raw_sha256,
        "threshold": THRESHOLD,
        "rows_written": len(written),
        "rows_kept": len(kept),
        "per_intent_written": _per_intent(written),
        "per_intent_kept": per_intent,
        "dropped_within_file": len(written) - len(unique),
        "dropped_leakage": dropped,
        "dropped_leakage_rows": int(leaked.sum()),
        "dropped_known_words_only": known_alone,
        "dropped_known_words_only_summary": _known_only_summary(
            ref, unique["text"][only_known], highest_plain[only_known]
        ),
        "band_0.8_to_0.9": {
            name: _count_share(_in_band(top[~leaked])) for name, top in top_score.items()
        },
        "near_bitext_train": {
            "at_least_0.9": _count_share(to_train >= THRESHOLD),
            "band_0.8_to_0.9": _count_share(_in_band(to_train)),
        },
        "variety": spread,
        "combined_train_rows": len(bitext_train) + len(kept),
    }
    return PreparedVaried(kept, report)


def write_outputs(
    result: PreparedVaried,
    bitext_train_path: str | Path,
    processed_dir: str | Path,
    report_path: str | Path,
) -> list[Path]:
    """varied_train.csv, bitext_varied_train.csv and the report's `varied` section."""
    train = pd.read_csv(bitext_train_path, dtype=str, keep_default_na=False)
    added = result.kept[list(COLUMNS)]
    combined = pd.concat([train, added.assign(tags="")], ignore_index=True)
    processed_dir, report_path = Path(processed_dir), Path(report_path)
    sections = _read_report(report_path) if report_path.exists() else {}
    sections["varied"] = result.report
    processed_dir.mkdir(parents=True, exist_ok=True)
    paths = [processed_dir / "varied_train.csv", processed_dir / "bitext_varied_train.csv"]
    for path, frame in zip(paths, (added, combined), strict=True):
        frame.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(sections, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return [*paths, report_path]


# --- blind label check ---


def blind_sample(kept: pd.DataFrame, n: int = BLIND_SIZE, seed: int = SEED) -> pd.DataFrame:
    """n kept rows (from load_written) as id, text, intent in id order; id is the file line."""
    if len(kept) < n:
        raise ValueError(f"blind check needs {n} rows, the file has {len(kept)} rows")
    sample = kept.sample(n=n, random_state=seed).sort_values("line")
    return sample.rename(columns={"line": "id"})[["id", "text", "intent"]].reset_index(drop=True)


def _checker_labels(sample: pd.DataFrame, labels: pd.DataFrame) -> dict[int, str]:
    """The checker's intent per sampled id. Errors never quote a cell that is not an id."""
    if sorted(labels.columns) != ["id", "intent"]:
        raise ValueError("labels: columns must be exactly id,intent")
    ids = []
    for row, value in enumerate(labels["id"], start=1):
        if not str(value).isdecimal():
            raise ValueError(f"labels row {row}: id is not a whole number")
        ids.append(int(value))
    wanted = {int(i) for i in sample["id"]}
    problems = {
        "missing": wanted - set(ids),
        "extra": set(ids) - wanted,
        "repeated": {i for i in ids if ids.count(i) > 1},
    }
    if any(problems.values()):
        raise ValueError(
            "labels: "
            + "; ".join(
                f"{name} ids: {', '.join(map(str, sorted(found)))}"
                for name, found in problems.items()
                if found
            )
        )
    checker = dict(zip(ids, labels["intent"], strict=True))
    unknown = sorted(i for i, intent in checker.items() if intent not in INTENTS)
    if unknown:
        listed = ", ".join(map(str, unknown))
        raise ValueError(f"labels: intent is not one of the {len(INTENTS)} for ids {listed}")
    return checker


def score_blind_check(sample: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Writer's intent against the checker's. No message text; no row is edited or removed."""
    checker = _checker_labels(sample, labels)
    disagreements = [
        {"line": int(i), "writer_intent": writer, "checker_intent": checker[int(i)]}
        for i, writer in zip(sample["id"], sample["intent"], strict=True)
        if checker[int(i)] != writer
    ]
    return {
        "seed": SEED,
        "sample_size": len(sample),
        "agree": len(sample) - len(disagreements),
        "disagreements": disagreements,
    }
