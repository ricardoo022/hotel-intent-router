"""Clean and split Bitext (plan M1.1 item B3; data-audit B1, B2, B5).

Steps, in order (spec section 2):
1. load: keep instruction -> text, intent, tags; relabel to our 23 intents.
2. fix_templates: the template bugs `<statio>` and `<statil>` -> `station`.
3. remove_near_copies: in file order, keep a message only if no already-kept
   message with the SAME intent is >= 0.9 similar. Removes exact and
   normalized duplicates too. Same wording under two intents is kept.
4. split: stratified 80/10/10 by intent, seed 42. Parts stay in the split's
   shuffled order: the raw file is grouped by intent, so file order would
   give one intent after another to anything reading a part top to bottom.

One SimilarityModel, fitted once on the 25,000 cleaned messages, is used for
removal and every leakage check (refitting shifts scores around 0.9).
"""

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from hotel_router.labels import to_intent
from hotel_router.similarity import THRESHOLD, SimilarityModel, normalize

COLUMNS: tuple[str, ...] = ("text", "intent", "tags")
SEED = 42


def load(path: str | Path) -> pd.DataFrame:
    """Raw Bitext CSV -> columns text, intent (our 23), tags.

    Every cell is read as written: a message "None" or "NA" stays a message
    (pandas would turn it into a missing value). An empty message stops the pipeline.
    """
    raw = pd.read_csv(
        path, usecols=["instruction", "intent", "tags"], dtype=str, keep_default_na=False
    )
    empty = raw.index[raw["instruction"].str.strip() == ""]
    if len(empty):
        raise ValueError(f"{len(empty)} empty messages, first at row {empty[0]}")
    return pd.DataFrame(
        {
            "text": raw["instruction"],
            "intent": raw["intent"].map(to_intent),
            "tags": raw["tags"],
        }
    )


# Leftover template placeholders in Bitext (data-audit B5): 104 rows, 1 row.
TEMPLATE_FIXES: dict[str, str] = {"<statio>": "station", "<statil>": "station"}


def fix_templates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Replace leftover placeholders. Returns a copy and the number of rows fixed."""
    text = df["text"]
    has_bug = pd.Series(False, index=df.index)
    for bug, word in TEMPLATE_FIXES.items():
        has_bug |= text.str.contains(bug, regex=False)
        text = text.str.replace(bug, word, regex=False)
    fixed = df.copy()
    fixed["text"] = text
    return fixed, int(has_bug.sum())


def remove_near_copies(
    df: pd.DataFrame, model: SimilarityModel, threshold: float = THRESHOLD
) -> pd.DataFrame:
    """Greedy, in file order, within each intent. Kept rows keep their index and order."""
    X = model.transform(df["text"])
    intents = df["intent"].to_numpy()
    keep = np.zeros(len(df), dtype=bool)
    for intent in np.unique(intents):
        pos = np.flatnonzero(intents == intent)  # ascending = file order
        sims = (X[pos] @ X[pos].T).toarray()
        kept: list[int] = []
        for i in range(len(pos)):
            if not kept or sims[i, kept].max() < threshold:
                kept.append(i)
        keep[pos[kept]] = True
    return df[keep]


def check_no_shared_text(parts: dict[str, pd.DataFrame]) -> None:
    """Stop if the same normalized text is in two parts (even under different intents)."""
    texts = {name: set(part["text"].map(normalize)) for name, part in parts.items()}
    for a, b in combinations(texts, 2):
        shared = texts[a] & texts[b]
        if shared:
            example = sorted(shared)[0]
            raise ValueError(
                f"{len(shared)} normalized texts in both {a} and {b}, e.g. {example!r}"
            )


def split(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 80/10/10 by intent, in the split's shuffled order (not file order).

    Rows with the same normalized text (kept because their intents differ) go to
    the same part: only the first of them is split at random, the others follow it.
    With no such rows (Bitext) this is a plain stratified split.
    """
    norm = df["text"].map(normalize)
    first = df[~norm.duplicated()]
    train, rest = train_test_split(
        first, test_size=0.2, stratify=first["intent"], random_state=seed
    )
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["intent"], random_state=seed)
    parts = []
    for part in (train, val, test):
        followers = df[norm.duplicated() & norm.isin(set(norm[part.index]))]
        parts.append(pd.concat([part, followers]))
    check_no_shared_text(dict(zip(("train", "val", "test"), parts, strict=True)))
    return tuple(parts)


def nearest_same_intent(
    model: SimilarityModel, reference: pd.DataFrame, queries: pd.DataFrame
) -> pd.Series:
    """For each query: highest similarity to a reference message of the same intent (0 if none)."""
    R = model.transform(reference["text"])
    Q = model.transform(queries["text"])
    ref_intents = reference["intent"].to_numpy()
    q_intents = queries["intent"].to_numpy()
    out = np.zeros(len(queries))
    for intent in np.unique(q_intents):
        q = np.flatnonzero(q_intents == intent)
        r = np.flatnonzero(ref_intents == intent)
        if len(r):
            out[q] = (Q[q] @ R[r].T).toarray().max(axis=1)
    return pd.Series(out, index=queries.index)


def max_similarity_between_parts(
    model: SimilarityModel, parts: dict[str, pd.DataFrame]
) -> dict[tuple[str, str], float]:
    """Highest same-intent similarity for every pair of parts.

    An empty part stops with an error: its max would be NaN, and NaN >= 0.9 is
    False, so a safety stop would let it through.
    """
    for name, part in parts.items():
        if part.empty:
            raise ValueError(f"{name} is empty")
    return {
        (a, b): float(nearest_same_intent(model, parts[a], parts[b]).max())
        for a, b in combinations(parts, 2)
    }


@dataclass(frozen=True)
class PreparedBitext:
    raw: pd.DataFrame  # after load + relabel
    cleaned: pd.DataFrame  # after the template fixes
    n_template_fixed: int
    model: SimilarityModel  # fitted once on `cleaned`
    deduplicated: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    max_similarity_between_parts: dict[tuple[str, str], float]
    raw_sha256: str = ""  # fingerprint of the raw file: a re-download that differs shows here


def prepare(path: str | Path, threshold: float = THRESHOLD, seed: int = SEED) -> PreparedBitext:
    """All B3 steps on the raw file. Writes nothing (that is the B4 script)."""
    raw = load(path)
    cleaned, n_fixed = fix_templates(raw)
    model = SimilarityModel().fit(cleaned["text"])
    dedup = remove_near_copies(cleaned, model, threshold)
    train, val, test = split(dedup, seed)
    worst = max_similarity_between_parts(model, {"train": train, "val": val, "test": test})
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return PreparedBitext(raw, cleaned, n_fixed, model, dedup, train, val, test, worst, sha)


# --- B4: report and outputs ---

LEAKAGE_LEVELS = (0.9, 0.85, 0.8)


def bitext_report(p: PreparedBitext, threshold: float = THRESHOLD, seed: int = SEED) -> dict:
    """The `bitext` section of results/data_report.json (plan M1.1 item B4)."""
    import platform

    import scipy
    import sklearn

    parts = {"train": p.train, "val": p.val, "test": p.test}
    # Random split of the cleaned data, for comparison only (not a pipeline output).
    r_train, r_rest = train_test_split(
        p.cleaned, test_size=0.2, stratify=p.cleaned["intent"], random_state=seed
    )
    _, r_test = train_test_split(
        r_rest, test_size=0.5, stratify=r_rest["intent"], random_state=seed
    )
    nearest = {
        "random_split": nearest_same_intent(p.model, r_train, r_test),
        "our_split": nearest_same_intent(p.model, p.train, p.test),
    }
    tags = sorted(set("".join(p.cleaned["tags"])))
    return {
        "raw_file_sha256": p.raw_sha256,
        "rows": {
            "raw": len(p.raw),
            "after_template_fixes": len(p.cleaned),
            "after_near_copy_removal": len(p.deduplicated),
            **{name: len(part) for name, part in parts.items()},
        },
        "removed": {
            "template_fixes_rows_changed": p.n_template_fixed,
            "near_copy_removal": len(p.cleaned) - len(p.deduplicated),
        },
        "rows_per_intent": {
            name: {intent: int(n) for intent, n in sorted(part["intent"].value_counts().items())}
            for name, part in parts.items()
        },
        "threshold": threshold,
        "seed": seed,
        "highest_same_intent_similarity_between_parts": {
            f"{a}-{b}": v for (a, b), v in p.max_similarity_between_parts.items()
        },
        "test_share_with_same_intent_train_message_at_least": {
            split_name: {str(level): float((sims >= level).mean()) for level in LEAKAGE_LEVELS}
            for split_name, sims in nearest.items()
        },
        "tag_share": {
            tag: {
                "raw": float(p.cleaned["tags"].str.contains(tag, regex=False).mean()),
                "after_near_copy_removal": float(
                    p.deduplicated["tags"].str.contains(tag, regex=False).mean()
                ),
            }
            for tag in tags
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }


def write_outputs(
    p: PreparedBitext,
    report: dict,
    processed_dir: str | Path,
    report_path: str | Path,
    threshold: float = THRESHOLD,
) -> None:
    """Write the three CSVs and the report's `bitext` section.

    Safety stop: if any same-intent similarity between parts is >= threshold
    (or not a number), raise and write nothing.
    """
    # Check each pair: max() would skip a NaN that is not first, and NaN >= 0.9 is False.
    bad = {pair: v for pair, v in p.max_similarity_between_parts.items() if not v < threshold}
    if bad:
        raise ValueError(
            f"same-intent similarity between parts {bad} (must be < {threshold}); nothing written"
        )
    processed_dir, report_path = Path(processed_dir), Path(report_path)
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", p.train), ("val", p.val), ("test", p.test)):
        part.to_csv(
            processed_dir / f"bitext_{name}.csv",
            columns=list(COLUMNS),
            index=False,
            lineterminator="\n",
        )
    sections = json.loads(report_path.read_text()) if report_path.exists() else {}
    sections["bitext"] = report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(sections, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
