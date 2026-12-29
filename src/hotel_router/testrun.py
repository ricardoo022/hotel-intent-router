"""M4 E1: the single test run. Error messages name files and counts, never a message."""

import hashlib
import io
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hotel_router import baseline
from hotel_router.calibration import scaled_confidence
from hotel_router.frozen import frozen
from hotel_router.labels import INTENTS
from hotel_router.neighbours import near_mask
from hotel_router.synthetic import build_reference
from hotel_router.varied import check_raw_bitext

# in reporting order
EXPECTED_ROWS = {"bitext_test": 1681, "synthetic_test": 530, "synthetic_test_probes": 30}
_EXTRA_COLUMN = {"synthetic_test": "off_list_kind", "synthetic_test_probes": "shortcut"}
SEEDS = (42, 43, 44, 45, 46)
DISTILBERT_FILE = "predictions_distilbert_test.csv"
BASELINE_FILE = "predictions_baseline_test.csv"
EXTRA_FILE = "m4_test_extra.csv"
RUN_FILE = "m4_test_run.json"
CALIBRATION_FILE = "m4_seed_calibration.json"
LLM_FILE = "predictions_llm_test.csv"
JOURNAL_FILE = "m4_llm_journal.jsonl"
LLM_META_FILE = "m4_llm_test_meta.json"
TOKENS = {
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
    "total_tokens": "total_tokens",
}


class Refused(ValueError):
    """A check of ours failed. The message holds paths and counts only, so it can be printed."""


def _check_sha(path: Path, sha: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise Refused(f"{path}: SHA-256 differs from the frozen one")


def check_test_files(processed_dir: Path) -> None:
    """Stop unless the three test files are the frozen ones. Reads bytes only."""
    for name, sha in (
        ("bitext_test.csv", frozen.test_file_sha_bitext),
        ("synthetic_test.csv", frozen.test_file_sha_synthetic),
        ("synthetic_test_probes.csv", frozen.test_file_sha_probes),
    ):
        _check_sha(Path(processed_dir) / name, sha)


def check_frozen_files(processed_dir: Path, model_dir: Path) -> None:
    """Stop unless the test files and the weights are the frozen ones. Reads bytes only."""
    check_test_files(processed_dir)
    _check_sha(Path(model_dir) / "model.safetensors", frozen.distilbert_weights_sha256)


def load_test(processed_dir: Path) -> pd.DataFrame:
    """The three test sets as one frame; an empty gold is an off-list message."""
    parts = []
    for name, expected in EXPECTED_ROWS.items():
        path = Path(processed_dir) / f"{name}.csv"
        columns = ["text", "intent"] + ([_EXTRA_COLUMN[name]] if name in _EXTRA_COLUMN else [])
        part = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
        part = part.rename(columns={"intent": "gold"})
        unknown = int((~part["gold"].isin([*INTENTS, ""])).sum())
        if unknown:
            raise Refused(f"{path}: intent outside INTENTS on {unknown} row(s)")
        if name != "synthetic_test" and (part["gold"] == "").any():
            raise Refused(f"{path}: off-list row outside synthetic_test")
        if len(part) != expected:
            raise Refused(f"{path}: {len(part)} rows, expected {expected}")
        parts.append(part.assign(set=name, row=range(len(part))))
    frame = pd.concat(parts, ignore_index=True).fillna({"shortcut": "", "off_list_kind": ""})
    return frame[["text", "gold", "set", "shortcut", "row", "off_list_kind"]]


def score_distilbert(
    rows: pd.DataFrame, logits: torch.Tensor, temperature: float, seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """The prediction rows of one seed, and the confidence before temperature."""
    top, confidence = scaled_confidence(logits, temperature)
    _, raw = scaled_confidence(logits, 1.0)
    out = rows.assign(
        predicted=[INTENTS[i] for i in top],
        confidence=confidence.round(baseline.DIGITS),
        seed=seed,
    )
    return out[list(frozen.predictions_columns)], raw.round(baseline.DIGITS)


def score_baseline(rows: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """One fit on the varied training file with the M2 settings."""
    model = baseline.build_model().fit(train["text"], train["intent"])
    return baseline.predict(model, rows).assign(seed=42)[list(frozen.predictions_columns)]


def git_commit(root: Path) -> str:
    """HEAD, refused while the code that would score has uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain", "--", "scripts", "src"):
        raise Refused(f"{root}: scripts/ or src/ has uncommitted changes")
    return git("rev-parse", "HEAD")


def _read_train(processed_dir: Path) -> pd.DataFrame:
    path = processed_dir / baseline.VARIED_TRAIN_FILE
    return pd.read_csv(path, usecols=["text", "intent"], dtype=str, keep_default_na=False)


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, float_format=f"%.{baseline.DIGITS}f").encode("utf-8")


def run_local(
    model_root: Path,
    raw: Path,
    processed_dir: Path,
    results_dir: Path,
    out_dir: Path,
    root: Path,
    logits_of,
) -> dict:
    """Score DistilBERT (five seeds) and the baseline once; all four files or none.

    `logits_of(model_dir, texts)` gives the logits of a saved model.
    """
    paths = [out_dir / n for n in (DISTILBERT_FILE, BASELINE_FILE, EXTRA_FILE, RUN_FILE)]
    for path in paths:
        if path.exists():
            raise Refused(f"{path} already exists: one test run")
    commit = git_commit(root)

    model_dirs = {seed: model_root / f"distilbert_varied_seed{seed}" for seed in SEEDS}
    check_frozen_files(processed_dir, model_dirs[42])
    calibration = json.loads((results_dir / CALIBRATION_FILE).read_text(encoding="utf-8"))
    for seed in SEEDS:
        _check_sha(model_dirs[seed] / "model.safetensors", calibration[str(seed)]["weights_sha256"])
    try:
        check_raw_bitext(raw, results_dir / "data_report.json")
    except ValueError as error:
        raise Refused(str(error)) from None

    rows = load_test(processed_dir)
    varied = pd.read_csv(
        processed_dir / "varied_train.csv", usecols=["text"], dtype=str, keep_default_na=False
    )
    reference = build_reference(raw, processed_dir / "bitext_train.csv")
    near = near_mask(reference, rows["text"], varied["text"])

    distil, extra = [], []
    for seed in SEEDS:
        logits = logits_of(model_dirs[seed], rows["text"].tolist())
        predictions, raw_confidence = score_distilbert(
            rows, logits, calibration[str(seed)]["temperature"], seed
        )
        distil.append(predictions)
        part = rows[["set", "row"]].assign(
            seed=seed,
            confidence_raw=raw_confidence,
            near=near,
            off_list_kind=rows["off_list_kind"],
        )
        extra.append(part)
    base = score_baseline(rows, _read_train(processed_dir))

    record = {
        "commit": commit,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "rows": {name: int((rows["set"] == name).sum()) for name in EXPECTED_ROWS},
        "near": {name: int(near[rows["set"] == name].sum()) for name in EXPECTED_ROWS},
        "versions": {
            "python": platform.python_version(),
            **{n: version(n) for n in ("numpy", "pandas", "scikit-learn", "torch", "transformers")},
        },
    }
    contents = [
        _csv(pd.concat(distil)),
        _csv(base),
        _csv(pd.concat(extra)),
        (json.dumps(record, indent=2) + "\n").encode("utf-8"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, content in zip(paths, contents, strict=True):
        with path.open("xb") as file:
            file.write(content)
    return record


def rehearse(model_dir: Path, processed_dir: Path, results_dir: Path, logits_of) -> dict:
    """The test run's scoring on validation; Refused unless it repeats the committed rows."""
    rows = baseline.load_validation(Path(processed_dir))
    synth = rows[rows["set"] == "synthetic_val"]
    logits = logits_of(model_dir, synth["text"].tolist())
    distil, _ = score_distilbert(synth, logits, frozen.temperature_t, 42)
    base = score_baseline(rows, _read_train(processed_dir))

    for scored, name, with_confidence in (
        (distil, "distilbert_varied_predictions_val_scaled.csv", True),
        (base, "baseline_varied_predictions_val.csv", False),
    ):
        path = results_dir / name
        committed = baseline.read_predictions(path)
        if with_confidence:
            committed = committed[committed["set"] == "synthetic_val"]
        if len(committed) != len(scored):
            raise Refused(f"{path}: {len(committed)} rows, scored {len(scored)}")
        wrong = np.zeros(len(scored), dtype=bool)
        for column in ("text", "predicted"):
            wrong |= scored[column].to_numpy() != committed[column].to_numpy()
        if with_confidence:
            gap = np.abs(scored["confidence"].to_numpy() - committed["confidence"].to_numpy())
            wrong |= gap > 1e-6 + 1e-12
        if wrong.any():
            raise Refused(f"{path}: {int(wrong.sum())} of {len(scored)} rows differ")
    return {"distilbert_rows": len(distil), "baseline_rows": len(base)}


def recording_opener(opener):
    """The same URL opener, counting attempts and keeping the last body's token usage."""

    def record(request, timeout):
        record.tries += 1
        record.usage = {}
        with opener(request, timeout=timeout) as response:
            raw = response.read()
        try:
            record.usage = dict(json.loads(raw)["usage"])
        except (ValueError, KeyError, TypeError):
            pass  # the caller reads the same bytes and decides what is wrong with them
        return io.BytesIO(raw)

    record.tries, record.usage = 0, {}
    return record


def _journal(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    content = path.read_bytes()
    *lines, last = content.split(b"\n")
    entries = [json.loads(line) for line in lines]
    if last:  # no newline: the run died while appending
        try:
            entries.append(json.loads(last))
        except ValueError:
            os.truncate(path, len(content) - len(last))  # that row is called again
        else:
            with path.open("ab") as file:
                file.write(b"\n")
    return {entry["row"]: entry for entry in entries}


def run_llm(
    processed_dir: Path, out_dir: Path, api_key: str, router, opener, sleep=time.sleep
) -> dict:
    """One paid call per in-list synthetic test row. `router` is scripts/07_llm_router.py.

    Every answer is journaled as it arrives, so a rerun pays only for the missing rows.
    """
    path = out_dir / LLM_FILE
    if path.exists():
        raise Refused(f"{path} already exists: one test run")
    if router.MODEL != frozen.llm_model or router.PROMPT != frozen.llm_prompt:
        raise Refused("the LLM model or prompt differs from the frozen one")
    check_test_files(processed_dir)
    rows = load_test(processed_dir)
    synthetic = rows[rows["set"] == "synthetic_test"]
    in_list = synthetic[synthetic["gold"] != ""]

    out_dir.mkdir(parents=True, exist_ok=True)
    journal_path = out_dir / JOURNAL_FILE
    answers = _journal(journal_path)
    for row, text in zip(in_list["row"], in_list["text"], strict=True):
        row = int(row)
        if row in answers:
            continue
        recorder = recording_opener(opener)
        try:
            result = router.call(text, api_key, opener=recorder, sleep=sleep)
        except (Exception, KeyboardInterrupt) as error:
            # another library's message can hold the key or the text: type name only
            reason = str(error) if type(error) is RuntimeError else type(error).__name__
            raise Refused(
                f"row {row} failed ({reason}); {len(answers)} answer(s) are in {journal_path}"
            ) from None
        entry = {
            "row": row,
            "predicted": result["predicted"],
            "cost_usd": result["cost_usd"],
            "response_seconds": result["response_seconds"],
            **{name: recorder.usage.get(key) for name, key in TOKENS.items()},
            "tries": recorder.tries,
            "served_model": result["served_model"],
            "provider": result["provider"],
        }
        with journal_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
        answers[row] = entry
        if len(answers) % 25 == 0:
            print(f"{len(answers)} of {len(in_list)} calls done")

    done = [answers[int(row)] for row in in_list["row"]]
    predictions = pd.DataFrame(
        {
            "text": in_list["text"].to_list(),
            "gold": in_list["gold"].to_list(),
            "predicted": [a["predicted"] for a in done],
            "confidence": "",
            "set": "synthetic_test",
            "cost_usd": pd.array([a["cost_usd"] for a in done], dtype="Float64"),
            "response_seconds": [a["response_seconds"] for a in done],
            **{name: pd.array([a[name] for a in done], dtype="Int64") for name in TOKENS},
            "tries": [a["tries"] for a in done],
        }
    )
    meta = {
        "model": router.MODEL,
        "temperature": router.TEMPERATURE,
        "prompt": router.PROMPT,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "served_models": sorted({a["served_model"] for a in done if a["served_model"]}),
        "providers": sorted({a["provider"] for a in done if a["provider"]}),
        "off_list_rows_not_sent": len(synthetic) - len(in_list),
        "invalid_rows": [a["row"] for a in done if not a["predicted"]],
    }
    text = json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    (out_dir / LLM_META_FILE).write_text(text, encoding="utf-8")
    # last: its presence means the run is complete
    predictions.to_csv(path, index=False, encoding="utf-8", mode="x")
    return meta
