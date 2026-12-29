"""M4 E1: temperature and keep-95% threshold for DistilBERT seeds 42-46, on validation only.

Reads each seed's val prediction file, keeps the synthetic_val rows and recomputes the
logits on CPU from the saved model, as scripts/14_calibrate.py does. Writes
m4_seed_calibration.json to --out-dir. Exits 1 and writes nothing if the file exists, a
seed agrees with its committed predictions on under 99% of rows, a fit does not converge
or gets worse, or seed 42 differs from the frozen T or threshold. Never opens a test file.

Usage: uv run python scripts/15_calibrate_seeds.py --model-root PATH
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hotel_router.calibration import fit_temperature, keep_threshold, scaled_confidence
from hotel_router.distilbert import load_config
from hotel_router.frozen import frozen
from hotel_router.labels import INTENTS

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = "m4_seed_calibration.json"
SEEDS = (42, 43, 44, 45, 46)
MIN_AGREEMENT = 0.99

_spec = importlib.util.spec_from_file_location("calibrate", ROOT / "scripts/14_calibrate.py")
_calibrate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_calibrate)
compute_logits = _calibrate.compute_logits


class Rejected(Exception):
    """A seed that must not be used; the message holds counts only."""


def calibrate_seed(seed: int, results_dir: Path, model_dir: Path, settings: dict) -> dict:
    """One seed's entry; Rejected if it must not be used."""
    suffix = "" if seed == 42 else f"_seed{seed}"
    path = results_dir / f"distilbert_varied{suffix}_predictions_val.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    val = frame[frame["set"] == "synthetic_val"]
    logits = compute_logits(model_dir, val["text"].tolist(), settings)

    top, _ = scaled_confidence(logits, 1.0)
    matches = int((np.array([INTENTS[i] for i in top]) == val["predicted"].to_numpy()).sum())
    if matches / len(val) < MIN_AGREEMENT:
        raise Rejected(f"CPU predictions agree on only {matches}/{len(val)} rows (< 99%)")

    in_list = (val["gold"] != "").to_numpy()
    in_logits = logits[torch.from_numpy(in_list.copy())]
    gold = torch.tensor([INTENTS.index(g) for g in val["gold"][in_list]])
    fit = fit_temperature(in_logits, gold)
    if not fit["converged"]:
        raise Rejected("the temperature fit did not converge")
    if fit["nll_after"] > fit["nll_before"]:
        raise Rejected("NLL got worse")
    _, confidence = scaled_confidence(in_logits, fit["temperature"])
    return {
        "temperature": round(fit["temperature"], 6),
        "threshold": round(keep_threshold(confidence), 6),
        "converged": fit["converged"],
        "rows_matching": matches,
        "rows": len(val),
        "weights_sha256": hashlib.sha256(
            (model_dir / "model.safetensors").read_bytes()
        ).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--model-root", type=Path, required=True)
    args.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args.add_argument("--config", type=Path, default=ROOT / "configs/distilbert_b1.json")
    a = args.parse_args(argv)

    out = a.out_dir / OUTPUT_FILE
    if out.exists():
        print(f"refusing to overwrite {out}")
        return 1
    entries = {}
    for seed in SEEDS:
        model_dir = a.model_root / f"distilbert_varied_seed{seed}"
        try:
            entry = calibrate_seed(seed, a.results_dir, model_dir, load_config(a.config))
        except Rejected as error:
            print(f"seed {seed} rejected, model {model_dir}: {error}")
            return 1
        except (OSError, ValueError, KeyError) as error:
            print(f"seed {seed} failed ({type(error).__name__}), model {model_dir}")
            return 1
        print(
            f"seed {seed}: T {entry['temperature']:.6f}, threshold {entry['threshold']:.6f}, "
            f"same predictions {entry['rows_matching']}/{entry['rows']}"
        )
        entries[str(seed)] = entry

    declared = entries["42"]["temperature"], entries["42"]["threshold"]
    if declared != (frozen.temperature_t, frozen.distilbert_threshold):
        print("seed 42 differs from the frozen T or threshold")
        return 1
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
