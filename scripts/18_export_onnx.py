"""M5 B1: export the M4 DistilBERT to ONNX and check it matches PyTorch on the validation set.

Usage: uv run python scripts/18_export_onnx.py [--output-dir models/onnx] [--check-output PATH]
Also writes the proof (hashes and match counts) to results/m5_export_check.json.
Exit 0 when every validation prediction matches, 1 otherwise.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hotel_router.latency import report_path  # noqa: E402
from hotel_router.model_utils import load_onnx_model, load_pytorch_model  # noqa: E402
from hotel_router.onnx_export import (  # noqa: E402
    check_source_model,
    compare_scaled_confidence,
    export_model_to_onnx,
    validate_onnx_matches_pytorch,
)

CHECKPOINT = ROOT / "models" / "distilbert_varied_seed42"
# M4 freeze value (docs/data-audit.md)
FROZEN_SHA256 = "99b083cc2079d5464fe92ad9648c5ee8dbdbd9e656d98059a28bc60900be950f"
SCALED_CSV = ROOT / "results" / "distilbert_varied_predictions_val_scaled.csv"
TEMPERATURE_JSON = ROOT / "results" / "distilbert_temperature_scaling.json"
VAL_CSV = ROOT / "data" / "processed" / "synthetic_val.csv"
CHECK_OUTPUT = ROOT / "results" / "m5_export_check.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "models" / "onnx"))
    parser.add_argument("--check-output", default=str(CHECK_OUTPUT))
    args = parser.parse_args()

    try:
        source_sha256 = check_source_model(str(CHECKPOINT), FROZEN_SHA256)
    except ValueError as err:
        print(f"Source model check failed: {err}", file=sys.stderr)
        return 1

    model = load_pytorch_model(str(CHECKPOINT), "cpu")
    val = pd.read_csv(VAL_CSV)
    texts, intents = val["text"].tolist(), val["intent"].tolist()

    info = export_model_to_onnx(model, str(CHECKPOINT), args.output_dir, texts[:1])
    try:
        result = validate_onnx_matches_pytorch(model, info["onnx_path"], texts, intents)
    except AssertionError as err:
        print(f"Validation failed: {err}", file=sys.stderr)
        return 1

    print(
        f"Model exported to {info['onnx_path']}. Size: {info['model_size_mb']:.1f} MB. "
        f"Validation: {result['matches']}/{result['total']} match."
    )
    if not result["all_match"]:
        return 1

    temperature = json.loads(TEMPERATURE_JSON.read_text())["temperature"]
    scaled = compare_scaled_confidence(
        load_onnx_model(info["onnx_path"]), texts, str(SCALED_CSV), temperature
    )
    print(
        f"Scaled confidence: {scaled['same_intent']}/{scaled['rows']} same intent, "
        f"max diff {scaled['max_confidence_diff']:.1e}"
    )
    check = {
        "source_model_sha256": source_sha256,
        "onnx_sha256": hashlib.sha256(Path(info["onnx_path"]).read_bytes()).hexdigest(),
        "pytorch_matches": result["matches"],
        "pytorch_total": result["total"],
        "scaled_same_intent": scaled["same_intent"],
        "scaled_rows": scaled["rows"],
        "max_confidence_diff": float(f"{scaled['max_confidence_diff']:.3g}"),
        "rows_over_0_001": scaled["rows_over_0_001"],
        "temperature": temperature,
        "onnx_path": report_path(info["onnx_path"]),
    }
    out = Path(args.check_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(check, indent=2, sort_keys=True) + "\n")
    ok = scaled["same_intent"] == scaled["rows"] == 280 and scaled["rows_over_0_001"] == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
