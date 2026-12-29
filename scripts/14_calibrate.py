"""M4 B1: fit the temperature and pick the keep-95% thresholds for DistilBERT and the baseline.

Reads the two val prediction files (never a test file), keeps the synthetic_val rows
(in-list: gold != "", off-list: gold == ""), recomputes the DistilBERT logits on CPU from
the saved model, fits T on the in-list rows, and writes three files to --out-dir:
distilbert_temperature_scaling.json, m4_thresholds.json and
distilbert_varied_predictions_val_scaled.csv (byte-identical on rerun). Exits 1 and writes
nothing if an input is bad, the CPU predictions agree with the committed file on under 99%
of rows, the fit does not converge or gets worse, or the permutation control is not beaten.
The scaled CSV keeps the CPU-predicted intent where it differs from the committed file
(at most 1% of rows; the count is in agreement_with_committed).

Usage: uv run python scripts/14_calibrate.py --model-dir PATH
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from hotel_router.calibration import (
    brier_score,
    expected_calibration_error,
    fit_temperature,
    keep_threshold,
    scaled_confidence,
    threshold_performance,
)
from hotel_router.distilbert import DIGITS, _logits, load_config, load_model
from hotel_router.labels import INTENTS

ROOT = Path(__file__).resolve().parent.parent
DISTILBERT_FILE = "distilbert_varied_predictions_val.csv"
BASELINE_FILE = "baseline_varied_predictions_val.csv"
SCALED_FILE = "distilbert_varied_predictions_val_scaled.csv"
SCALING_FILE = "distilbert_temperature_scaling.json"
THRESHOLDS_FILE = "m4_thresholds.json"
RULE = (
    "keep 95% of 230 in-list synthetic val rows: 219th highest confidence; "
    "kept if confidence >= threshold"
)
SCHEMES = ("equal_mass_10", "equal_width_15")
SEED = 42
MIN_AGREEMENT = 0.99


def compute_logits(model_dir: Path, texts: list[str], settings: dict) -> torch.Tensor:
    """Float64 CPU logits of the saved model for each text, in order."""
    if not Path(model_dir).is_dir():
        raise OSError(f"model directory not found: {model_dir}")
    torch.set_num_threads(1)
    model, tokenizer = load_model(model_dir, "cpu")
    return _logits(model, tokenizer, texts, settings, "cpu").to(torch.float64)


def _round(value, digits: int = 4):
    """Round every float inside a nested structure; ints and None stay as they are."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v, digits) for v in value]
    return value


def _auroc(confidence: np.ndarray, in_list: np.ndarray) -> float:
    """How well low confidence separates off-list (positive) from in-list rows."""
    return float(roc_auc_score(y_true=~in_list, y_score=1 - confidence))


def _dump(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _synthetic_val(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    return frame[frame["set"] == "synthetic_val"].reset_index(drop=True)


def _ece_block(confidence: np.ndarray, correct: np.ndarray) -> dict:
    return {s: expected_calibration_error(confidence, correct, s) for s in SCHEMES}


def _control(logits: torch.Tensor, gold: torch.Tensor, real_nll: float, runs: int) -> dict:
    rng = np.random.default_rng(SEED)
    nlls = []
    for _ in range(runs):
        permuted = torch.from_numpy(rng.permutation(gold.numpy()))
        nlls.append(fit_temperature(logits, permuted)["nll_after"])
    at_or_below = sum(1 for v in nlls if v <= real_nll)
    return {
        "runs": runs,
        "seed": SEED,
        "nll_min": min(nlls),
        "nll_median": float(np.median(nlls)),
        "runs_at_or_below_real": at_or_below,
        "p": (1 + at_or_below) / (runs + 1),
    }


def main(argv: list[str] | None = None) -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--model-dir", type=Path, required=True)
    args.add_argument("--config", type=Path, default=ROOT / "configs/distilbert_b1.json")
    args.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args.add_argument("--control-runs", type=int, default=200)
    a = args.parse_args(argv)

    distilbert_path = a.results_dir / DISTILBERT_FILE
    baseline_path = a.results_dir / BASELINE_FILE
    try:
        settings = load_config(a.config)
        committed = _synthetic_val(distilbert_path)
        baseline = _synthetic_val(baseline_path)
        logits = compute_logits(a.model_dir, committed["text"].tolist(), settings)
    except (OSError, ValueError, KeyError) as error:
        print(f"cannot load inputs or model ({type(error).__name__}): {error}")
        return 1

    index = {intent: i for i, intent in enumerate(INTENTS)}
    unknown = sorted({g for g in committed["gold"] if g and g not in index})
    if unknown:
        print(f"unknown gold label(s) in {DISTILBERT_FILE}: {unknown}")
        return 1
    in_list = (committed["gold"] != "").to_numpy()
    gold_index = np.array([index.get(g, -1) for g in committed["gold"]])
    top_raw, conf_raw = scaled_confidence(logits, 1.0)

    predicted_now = np.array([INTENTS[i] for i in top_raw])
    matches = int((predicted_now == committed["predicted"].to_numpy()).sum())
    rows = len(committed)
    if matches / rows < MIN_AGREEMENT:
        print(f"CPU predictions agree with {DISTILBERT_FILE} on {matches}/{rows} rows (< 99%)")
        return 1

    in_logits = logits[torch.from_numpy(in_list.copy())]
    in_gold = torch.from_numpy(gold_index[in_list]).to(torch.int64)
    fit = fit_temperature(in_logits, in_gold)
    temperature = fit["temperature"]
    if not fit["converged"]:
        print("the temperature fit did not converge")
        return 1
    if fit["nll_after"] > fit["nll_before"]:
        print(f"NLL got worse: {fit['nll_before']:.6f} -> {fit['nll_after']:.6f}")
        return 1
    top_new, conf_new = scaled_confidence(logits, temperature)
    if not np.array_equal(top_new, top_raw):
        print("temperature changed the predicted intent of some rows")
        return 1

    correct = top_raw == gold_index
    gold_np = gold_index[in_list]
    probs_before = torch.softmax(in_logits, dim=1).numpy()
    probs_after = torch.softmax(in_logits / temperature, dim=1).numpy()
    before = _ece_block(conf_raw[in_list], correct[in_list])
    after = _ece_block(conf_new[in_list], correct[in_list])
    ece = {s: {"before": before[s], "after": after[s]} for s in SCHEMES}

    control = _control(in_logits, in_gold, fit["nll_after"], a.control_runs)
    if control["runs_at_or_below_real"] > 0:
        print(
            f"control failed: {control['runs_at_or_below_real']} of {control['runs']} "
            "permuted-label fits reach an NLL at or below the real fit"
        )
        return 1

    scaling = {
        "model": {"name": "distilbert_varied", "seed": SEED, "dir": a.model_dir.name},
        "fit_rows": int(in_list.sum()),
        **{
            k: v if k == "nll_per_step" else _round(v, 6 if k == "temperature" else 4)
            for k, v in fit.items()
        },
        "agreement_with_committed": {"rows_matching": matches, "rows": rows},
        "ece": _round(ece),
        "brier": {
            "before": round(brier_score(probs_before, gold_np), 4),
            "after": round(brier_score(probs_after, gold_np), 4),
        },
        "control": _round(control),
    }

    t_distil = keep_threshold(conf_new[in_list])
    base_in = (baseline["gold"] != "").to_numpy()
    base_conf = baseline["confidence"].to_numpy(dtype=np.float64)
    base_correct = (baseline["predicted"] == baseline["gold"]).to_numpy()
    t_base = keep_threshold(base_conf[base_in])
    t_raw = keep_threshold(conf_raw[in_list])
    same_routing = bool(((conf_raw >= t_raw) == (conf_new >= t_distil)).all())
    perf_distil = threshold_performance(conf_new, in_list, correct, t_distil)
    perf_base = threshold_performance(base_conf, base_in, base_correct, t_base)

    off_kept = [
        {
            "text": committed["text"][i],
            "predicted": predicted_now[i],
            "confidence_raw": float(conf_raw[i]),
            "confidence_scaled": float(conf_new[i]),
        }
        for i in np.flatnonzero(~in_list & (conf_new >= t_distil))
    ]
    off_kept.sort(key=lambda r: -r["confidence_scaled"])
    thresholds = {
        "rule": RULE,
        "distilbert": {
            "threshold": round(t_distil, 6),
            "threshold_without_temperature": round(t_raw, 6),
            "same_routing_without_temperature": same_routing,
            "off_list_auroc": _round(_auroc(conf_new, in_list)),
            "performance": _round(perf_distil),
            "uncaught_off_list": _round(off_kept),
        },
        "baseline": {
            "threshold": round(t_base, 6),
            "off_list_auroc": _round(_auroc(base_conf, base_in)),
            "performance": _round(perf_base),
        },
    }

    scaled = committed.copy()
    scaled["predicted"] = predicted_now
    scaled["confidence"] = conf_new
    a.out_dir.mkdir(parents=True, exist_ok=True)
    _dump(a.out_dir / SCALING_FILE, scaling)
    _dump(a.out_dir / THRESHOLDS_FILE, thresholds)
    scaled.to_csv(a.out_dir / SCALED_FILE, index=False, float_format=f"%.{DIGITS}f")

    em = ece["equal_mass_10"]
    print(f"T = {temperature:.4f} (converged: {fit['converged']})")
    print(f"ECE equal-mass 10: {em['before']['ece']:.4f} -> {em['after']['ece']:.4f}")
    for name, t, p in (("distilbert", t_distil, perf_distil), ("baseline", t_base, perf_base)):
        print(
            f"{name}: threshold {t:.4f}, in-list kept {p['in_list_kept_pct']:.1f}%, "
            f"off-list caught {p['off_list_caught_pct']:.1f}%"
        )
    print(
        "wrote "
        + ", ".join(str(a.out_dir / n) for n in (SCALING_FILE, THRESHOLDS_FILE, SCALED_FILE))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
