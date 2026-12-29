"""M4 E1: every test number, from the saved prediction files. Never opens a test file.

Reads the files written by scripts 15 and 16 in --results-dir and writes m4_metrics.json,
m4_reliability.png and the `m4` key of data_report.json to --out-dir. Refuses to overwrite.
Prints counts and metrics only, never a message.

Usage: uv run python scripts/17_test_metrics.py [--out-dir PATH]
"""

import argparse
import io
import json
from pathlib import Path

import matplotlib
import pandas as pd

from hotel_router import testmetrics, testrun

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
METRICS_FILE = "m4_metrics.json"
PLOT_FILE = "m4_reliability.png"
REPORT_FILE = "data_report.json"


def _table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def reliability_plot(calibration: dict) -> bytes:
    """Accuracy against mean confidence in each of the 10 equal-mass bins, seed 42."""
    figure, axis = plt.subplots(figsize=(5, 5), dpi=150)
    axis.plot([0, 1], [0, 1], color="grey", linestyle="--", label="perfectly calibrated")
    block = calibration["equal_mass_10"]
    for name, label, marker in (("before", "before T", "o"), ("after", "after T", "s")):
        bins = [b for b in block[name]["bins"] if b["count"]]
        axis.plot(
            [b["confidence"] for b in bins],
            [b["accuracy"] for b in bins],
            marker=marker,
            label=f"{label} (ECE {block[name]['ece']:.4f})",
        )
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean confidence", ylabel="accuracy")
    axis.set_title(f"DistilBERT seed 42, synthetic test ({calibration['rows']} in-list rows)")
    axis.legend()
    figure.tight_layout()
    image = io.BytesIO()
    figure.savefig(image, format="png", metadata={"Software": None})
    plt.close(figure)
    return image.getvalue()


def run(results_dir: Path, out_dir: Path) -> None:
    metrics_path, plot_path = out_dir / METRICS_FILE, out_dir / PLOT_FILE
    for path in (metrics_path, plot_path):
        if path.exists():
            raise testrun.Refused(f"{path} already exists: one test run")
    report = _json(results_dir / REPORT_FILE)
    out_report = out_dir / REPORT_FILE
    if out_report.exists() and "m4" in _json(out_report):
        raise testrun.Refused(f"{out_report}: the m4 key already exists: one test run")

    metrics = testmetrics.compute_metrics(
        _table(results_dir / testrun.DISTILBERT_FILE),
        _table(results_dir / testrun.BASELINE_FILE),
        _table(results_dir / testrun.LLM_FILE),
        _table(results_dir / testrun.EXTRA_FILE),
        _json(results_dir / testrun.CALIBRATION_FILE),
    )
    report = testmetrics.with_m4(report, metrics, _json(results_dir / testrun.RUN_FILE))

    # everything is serialized before the first write: a late error leaves no partial set
    plot = reliability_plot(metrics["calibration"])
    report_text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    metrics_text = json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    report_bytes, metrics_bytes = report_text.encode("utf-8"), metrics_text.encode("utf-8")

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path.write_bytes(plot)
    out_report.write_bytes(report_bytes)
    # last: its presence means the run is complete
    metrics_path.write_bytes(metrics_bytes)

    print(f"rows {metrics['rows']}")
    for name, head in metrics["headline"].items():
        print(
            f"{name}: accuracy {head['accuracy']}, macro-F1 {head['macro_f1']} "
            f"(95% CI {head['macro_f1_ci95']})"
        )
    test = metrics["comparisons"]["distilbert_vs_baseline"]
    print(f"McNemar DistilBERT vs baseline p = {test['p_value']:.3g}")
    gap = metrics["comparisons"]["llm_minus_distilbert"]
    print(f"LLM minus DistilBERT {gap['macro_f1_points']} points ({gap['band']})")
    for name, block in metrics["off_list"].items():
        print(
            f"{name}: off-list AUROC {block['auroc']}, caught {block['off_list_caught_pct']}%, "
            f"in-list to reception {block['in_list_to_reception_pct']}%"
        )
    print(f"wrote {metrics_path}, {plot_path}, {out_report}")


def main(argv: list[str] | None = None) -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args.add_argument("--out-dir", type=Path, default=ROOT / "results")
    a = args.parse_args(argv)

    try:
        run(a.results_dir, a.out_dir)
    except testrun.Refused as error:
        print(error)
        return 1
    except Exception as error:
        # No traceback and no message: a library's error can quote a test message.
        where = f" on {error.filename}" if isinstance(error, OSError) and error.filename else ""
        print(f"metrics failed ({type(error).__name__}){where}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
