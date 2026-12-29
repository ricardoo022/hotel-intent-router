"""Check the synthetic validation and test sets (plan M1.2 item B1; data-audit X1).

The files are written by hand; this module only checks them and reports.

Input checks (same as Bitext, audit "B3 input checks"): cells read as written,
columns exactly `text, intent` plus one notes column (sets: `off_list_kind`,
filled on off-list rows only; probes: `shortcut`, always filled; audit
2026-11-21; never a model input), no empty message (nor one with no letters or
digits, which the similarity tool would see as empty), intent one of the 23 or
empty (empty = off-list). Probes always have a real intent. Problems are named
by their physical line in the file (line 1 is the header).

Three similarity checks, all with the ONE similarity tool fitted on the 25,000
cleaned Bitext messages (never refitted on synthetic text):
1. against every Bitext row, any intent;
2. against every message in the other synthetic files;
3. against every other message in the same file.
A message is too similar if either score is >= 0.9: the plain score, or the
score after removing every word Bitext never uses ("second pass", X1), which
catches Bitext sentences padded with names and name-swapped twins.
"""

import csv
import hashlib
import json
import platform
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from hotel_router.bitext import SEED, fix_templates, load
from hotel_router.labels import INTENTS
from hotel_router.similarity import THRESHOLD, SimilarityModel, normalize

SET_COLUMNS: tuple[str, ...] = ("text", "intent", "off_list_kind")
PROBE_COLUMNS: tuple[str, ...] = ("text", "intent", "shortcut")
FILES: tuple[str, ...] = (
    "synthetic_val",
    "synthetic_val_probes",
    "synthetic_test",
    "synthetic_test_probes",
)
# The plan's report field; the files are written by hand in that model's sessions.
WRITTEN_BY = "claude-opus-5-5"
REVIEW_BAND = (
    0.8,
    THRESHOLD,
)  # closest Bitext row in this band (either score) -> read by hand in B2/B3
VARIETY_SEEDS = 20  # Bitext comparison figure: mean over this many equal-size samples
_CHUNK = 512


# --- input checks ---


def load_synthetic(path: str | Path, probes: bool = False) -> pd.DataFrame:
    """A synthetic CSV -> its three columns plus line (physical line where the row starts).

    Raises ValueError naming the line of the first problem.
    """
    columns = PROBE_COLUMNS if probes else SET_COLUMNS
    rows, lines = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None or tuple(header) != columns:
            raise ValueError(f"{path}: columns must be exactly {list(columns)}, got {header}")
        start = reader.line_num + 1
        for row in reader:
            if row:  # csv yields [] for a blank line: skip it
                if len(row) != len(columns):
                    raise ValueError(
                        f"{path}: line {start}: expected {len(columns)} fields, got {len(row)}"
                    )
                rows.append(row)
                lines.append(start)
            start = reader.line_num + 1
    if not rows:
        raise ValueError(f"{path}: no messages")
    for (text, intent, note), line in zip(rows, lines, strict=True):
        if not normalize(text):
            raise ValueError(f"{path}: line {line}: empty message (no letters or digits)")
        if intent and intent not in INTENTS:
            raise ValueError(f"{path}: line {line}: intent {intent!r} is not one of the 23")
        if probes and not intent:
            raise ValueError(f"{path}: line {line}: a probe needs a real intent, not off-list")
        if probes and not note.strip():
            raise ValueError(f"{path}: line {line}: a probe needs a shortcut (the word it tests)")
        if not probes and bool(note.strip()) == bool(intent):
            raise ValueError(
                f"{path}: line {line}: off_list_kind must be filled on off-list rows and only there"
            )
    rows = [[text, intent, note.strip()] for text, intent, note in rows]
    return pd.DataFrame({c: [r[i] for r in rows] for i, c in enumerate(columns)} | {"line": lines})


def load_review(path: str | Path, csv_path: str | Path) -> dict:
    """The hand-written review record of a set: blind label check + hand review of the 0.8-0.9 band.

    People and agents produce these numbers, not this script, so they are recorded, not re-derived.
    Checked here: required keys and counts add up, every disagreement names a real line of the set,
    and `file_sha256` matches the set file (a rewritten set makes its old review stale).
    """
    review = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("file_sha256", "blind_check", "hand_review"):
        if key not in review:
            raise ValueError(f"{path}: missing {key!r}")
    b = review["blind_check"]
    for key in ("sample_size", "agree", "disagreements"):
        if key not in b:
            raise ValueError(f"{path}: blind_check is missing {key!r}")
    if not (
        isinstance(b["agree"], int)
        and isinstance(b["sample_size"], int)
        and 0 <= b["agree"] <= b["sample_size"]
    ):
        raise ValueError(f"{path}: agree must be a whole number between 0 and sample_size")
    if b["agree"] + len(b["disagreements"]) != b["sample_size"]:
        raise ValueError(
            f"{path}: agree ({b['agree']}) + disagreements ({len(b['disagreements'])})"
            f" must equal sample_size ({b['sample_size']})"
        )
    if review["file_sha256"] != hashlib.sha256(Path(csv_path).read_bytes()).hexdigest():
        raise ValueError(
            f"{path}: {Path(csv_path).name} changed since this review was written; redo the review"
        )
    lines = set(load_synthetic(csv_path)["line"])
    for d in b["disagreements"]:
        if d.get("line") not in lines:
            raise ValueError(
                f"{path}: disagreement names line {d.get('line')}, "
                f"not a message line of {Path(csv_path).name}"
            )
    return review


def _lines(df: pd.DataFrame) -> np.ndarray:
    """Physical lines if the frame came from a file, else as if written without blank lines."""
    return df["line"].to_numpy() if "line" in df else np.arange(len(df)) + 2


# --- the one similarity tool ---


class _FrozenModel:
    """The fitted tool with `transform` only: nothing here can fit it again."""

    def __init__(self, model: SimilarityModel) -> None:
        self._model = model

    def transform(self, texts) -> csr_matrix:
        return self._model.transform(texts)


@dataclass(frozen=True)
class BitextReference:
    model: _FrozenModel
    texts: list[str]
    intents: list[str]
    known_words: frozenset[str]
    matrix: csr_matrix = field(repr=False)
    variety_pool: csr_matrix = field(
        repr=False
    )  # deduplicated Bitext train: the variety comparison
    raw_sha256: str = ""

    @classmethod
    def fit(cls, texts, intents, variety_texts=None, raw_sha256: str = "") -> "BitextReference":
        texts, intents = list(texts), list(intents)
        model = _FrozenModel(SimilarityModel().fit(texts))
        known = frozenset(w for t in texts for w in normalize(t).split())
        matrix = model.transform(texts)
        pool = matrix if variety_texts is None else model.transform(list(variety_texts))
        return cls(model, texts, intents, known, matrix, pool, raw_sha256)


def build_reference(raw_bitext: str | Path, bitext_train: str | Path) -> BitextReference:
    """The same 25,000 cleaned messages and the same fit as M1.1 (refitting gives identical scores).

    The variety comparison uses the deduplicated Bitext train file: the 25,000 still hold
    near-copies, which would make "less similar than Bitext" too easy to pass.
    """
    cleaned, _ = fix_templates(load(raw_bitext))
    train = pd.read_csv(bitext_train, dtype=str, keep_default_na=False)
    sha = hashlib.sha256(Path(raw_bitext).read_bytes()).hexdigest()
    return BitextReference.fit(cleaned["text"], cleaned["intent"], train["text"], sha)


def known_words_only(text: str, known_words: frozenset[str]) -> str:
    return " ".join(w for w in normalize(text).split() if w in known_words)


def _vectors(ref: BitextReference, texts) -> tuple[csr_matrix, csr_matrix]:
    texts = list(texts)
    return ref.model.transform(texts), ref.model.transform(
        [known_words_only(t, ref.known_words) for t in texts]
    )


def _best(queries: csr_matrix, refs: csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Highest cosine and its index in refs, for each query row (chunked to keep memory small)."""
    scores, index = [], []
    for start in range(0, queries.shape[0], _CHUNK):
        s = (queries[start : start + _CHUNK] @ refs.T).toarray()
        index.append(s.argmax(1))
        scores.append(s.max(1))
    return np.concatenate(scores), np.concatenate(index)


# --- check 1: against Bitext ---


def check_against_bitext(ref: BitextReference, df: pd.DataFrame) -> pd.DataFrame:
    """One row per message: plain and second-pass score to the closest Bitext row (any intent)."""
    plain, known = _vectors(ref, df["text"])
    score, i = _best(plain, ref.matrix)
    known_score, k = _best(known, ref.matrix)
    out = pd.DataFrame(
        {
            "line": _lines(df),
            "text": df["text"].to_numpy(),
            "intent": df["intent"].to_numpy(),
            "score": score,
            "nearest_text": [ref.texts[j] for j in i],
            "nearest_intent": [ref.intents[j] for j in i],
            "known_score": known_score,
            "known_nearest_text": [ref.texts[j] for j in k],
        }
    )
    out["rejected"] = (out["score"] >= THRESHOLD) | (out["known_score"] >= THRESHOLD)
    out["second_pass_only"] = out["rejected"] & (out["score"] < THRESHOLD)
    low, high = REVIEW_BAND
    top = out[["score", "known_score"]].max(axis=1)
    out["in_review_band"] = (top >= low) & (top < high) & ~out["rejected"]
    return out


# --- checks 2 and 3: between files, within a file ---


def similar_pairs(
    ref: BitextReference, a: pd.DataFrame, b: pd.DataFrame | None = None
) -> list[dict]:
    """Pairs >= 0.9 (plain or second pass): within `a` if `b` is None, else between `a` and `b`."""
    pa, ka = _vectors(ref, a["text"])
    pb, kb = (pa, ka) if b is None else _vectors(ref, b["text"])
    other = a if b is None else b
    lines_a, lines_b = _lines(a), _lines(other)
    plain, known = (pa @ pb.T).toarray(), (ka @ kb.T).toarray()
    hit = (plain >= THRESHOLD) | (known >= THRESHOLD)
    if b is None:
        hit = np.triu(hit, k=1)
    return [
        {
            "line_a": int(lines_a[i]),
            "line_b": int(lines_b[j]),
            "text_a": a["text"].iloc[i],
            "text_b": other["text"].iloc[j],
            "score": round(float(plain[i, j]), 4),
            "known_score": round(float(known[i, j]), 4),
            "second_pass_only": bool(plain[i, j] < THRESHOLD),
        }
        for i, j in zip(*np.nonzero(hit), strict=True)
    ]


# --- variety (B2/B3 acceptance) ---


def _mean_nearest_neighbour(m: csr_matrix) -> float:
    s = (m @ m.T).toarray()
    np.fill_diagonal(s, -1.0)  # a message is not its own neighbour
    return float(s.max(1).mean())


def bitext_nearest_neighbour(ref: BitextReference, n: int, seed: int = SEED) -> dict:
    """Mean nearest-neighbour similarity of equal-size random samples of the variety pool."""
    rng = np.random.default_rng(seed)
    pool = ref.variety_pool
    values = [
        _mean_nearest_neighbour(pool[np.sort(rng.choice(pool.shape[0], size=n, replace=False))])
        for _ in range(VARIETY_SEEDS)
    ]
    return {
        "mean": round(float(np.mean(values)), 4),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4),
        "samples": VARIETY_SEEDS,
        "sample_size": n,
    }


def variety(ref: BitextReference, df: pd.DataFrame, seed: int = SEED) -> dict:
    """Measurable variety rules. Names, dates in words, tones and typos are checked by hand."""
    words = df["text"].map(lambda t: len(t.split()))
    openings = df["text"].map(lambda t: " ".join(normalize(t).split()[:3])).value_counts()
    n = len(df)
    many = 1 < n <= ref.variety_pool.shape[0]
    return {
        "words_min": int(words.min()),
        "words_max": int(words.max()),
        "share_under_5_words": round(float((words < 5).mean()), 4),
        "share_over_30_words": round(float((words > 30).mean()), 4),
        "share_with_a_digit": round(float(df["text"].str.contains(r"\d").mean()), 4),
        "openings_used_more_than_twice": {k: int(v) for k, v in sorted(openings.items()) if v > 2},
        "mean_nearest_neighbour_similarity": round(
            _mean_nearest_neighbour(ref.model.transform(df["text"])), 4
        )
        if many
        else None,
        "bitext_train_mean_nearest_neighbour_similarity": bitext_nearest_neighbour(ref, n, seed)
        if many
        else None,
    }


# --- report ---


def _rows(d: pd.DataFrame, cols: list[str]) -> list[dict]:
    return [
        {
            c: (
                round(float(v), 4)
                if isinstance(v, (float, np.floating))
                else int(v)
                if isinstance(v, (np.integer,))
                else v
            )
            for c, v in r.items()
        }
        for r in d[cols].to_dict("records")
    ]


def file_report(ref: BitextReference, df: pd.DataFrame) -> dict:
    checked = check_against_bitext(ref, df)
    band = checked[checked["in_review_band"]]
    cols = [
        "line",
        "text",
        "intent",
        "score",
        "nearest_text",
        "nearest_intent",
        "known_score",
        "known_nearest_text",
    ]
    in_list = df[df["intent"] != ""]
    return {
        "rows": len(df),
        "rows_per_intent": {k: int(v) for k, v in sorted(in_list["intent"].value_counts().items())},
        "off_list": int((df["intent"] == "").sum()),
        **(
            {
                "off_list_kinds": {
                    k: int(v)
                    for k, v in sorted(
                        df.loc[df["intent"] == "", "off_list_kind"].value_counts().items()
                    )
                }
            }
            if "off_list_kind" in df
            else {}
        ),
        **(
            {"probes": _rows(df.assign(line=_lines(df)), ["line", "intent", "shortcut", "text"])}
            if "shortcut" in df
            else {}
        ),
        "bitext_check": {
            "rejected": _rows(checked[checked["rejected"]], cols),
            "rejected_by_second_pass_only": _rows(checked[checked["second_pass_only"]], cols),
            "closest_bitext_0.8_to_0.9": _rows(band, cols),
            "share_closest_bitext_0.8_to_0.9": round(len(band) / len(df), 4),
        },
        "within_file": similar_pairs(ref, df),
        "variety": variety(ref, df),
    }


def synthetic_report(
    ref: BitextReference, files: dict[str, pd.DataFrame], reviews: dict[str, dict] | None = None
) -> dict:
    """The `synthetic` section of results/data_report.json. `passed` is False if any check fails."""
    import scipy
    import sklearn

    per_file = {name: file_report(ref, df) for name, df in files.items()}
    for name, review in (reviews or {}).items():
        per_file[name]["review"] = review
    between = {
        f"{a}-{b}": similar_pairs(ref, files[a], files[b]) for a, b in combinations(files, 2)
    }
    passed = all(
        not f["bitext_check"]["rejected"] and not f["within_file"] for f in per_file.values()
    ) and not any(between.values())
    return {
        "written_by": WRITTEN_BY,
        "threshold": THRESHOLD,
        "review_band": list(REVIEW_BAND),
        "bitext_reference_rows": len(ref.texts),
        "raw_bitext_sha256": ref.raw_sha256,
        "seed": SEED,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "files": per_file,
        "between_files": between,
        "passed": passed,
    }


def write_report(report: dict, report_path: str | Path) -> None:
    """Write the `synthetic` section, keeping every other section of the report."""
    path = Path(report_path)
    sections = json.loads(path.read_text()) if path.exists() else {}
    sections["synthetic"] = report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sections, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
