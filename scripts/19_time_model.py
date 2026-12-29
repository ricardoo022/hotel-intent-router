"""M5 B1: measure ONNX inference latency per message on CPU and write results/m5_latency.json.

Usage: uv run python scripts/19_time_model.py [--onnx PATH] [--output PATH]
Timing is informational: exits 0 even when p95 is 20 ms or more.
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hotel_router.latency import generate_latency_report  # noqa: E402

ONNX_PATH = ROOT / "models" / "onnx" / "distilbert_varied_seed42.onnx"
VAL_CSV = ROOT / "data" / "processed" / "synthetic_val.csv"
OUTPUT = ROOT / "results" / "m5_latency.json"
P95_TARGET_MS = 20.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", default=str(ONNX_PATH))
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)

    if not Path(args.onnx).is_file():
        raise FileNotFoundError(f"ONNX file not found: {args.onnx}")
    size_mb = os.path.getsize(args.onnx) / 1e6
    generate_latency_report(args.onnx, str(VAL_CSV), args.output, size_mb)

    report = json.loads(Path(args.output).read_text())
    print(
        f"Latency report: median {report['median_ms']:.2f} ms, p95 {report['p95_ms']:.2f} ms. "
        f"Report saved to {args.output}"
    )
    if report["p95_ms"] >= P95_TARGET_MS:
        print("Warning: 95th percentile reaches the 20 ms target")
    return 0


if __name__ == "__main__":
    sys.exit(main())
