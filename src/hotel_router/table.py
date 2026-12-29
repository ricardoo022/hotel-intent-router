"""M3 X1: the 2x2 table (two training rows, five DistilBERT seeds) from the committed results.

Reads only the committed prediction and metrics files, the schedule and the seed list.
Never trains, never opens a test file.
"""

import json
import re
import statistics
from pathlib import Path

import pandas as pd

from hotel_router.baseline import metrics, read_predictions
from hotel_router.compare import band, bootstrap_macro_f1_ci, vs_baseline
from hotel_router.distilbert import load_config, load_seeds, seeded_name, with_seed

# row key -> (training file, baseline name, DistilBERT base name)
ROWS = {
    "bitext_only": ("bitext_train.csv", "baseline", "distilbert"),
    "bitext_varied": ("bitext_varied_train.csv", "baseline_varied", "distilbert_varied"),
}
BITEXT_TRAIN = "bitext_train.csv"
P_LEVEL = 0.05
SUMMARY_FIELDS = ("macro_f1", "accuracy", "off_list_auroc", "probes_right")
NOTES = [
    "Off-list AUROC and the shortcut probes are read-only here: no threshold or choice uses them.",
    "The probes are optimistic in the new-data row: its training messages were written with "
    "the same shortcut words.",
    "Every gain is on synthetic validation messages, not on real guest messages.",
]


def run_files(
    results_dir: str | Path, name: str, seed: int, declared_seed: int
) -> tuple[Path, Path]:
    """Metrics and predictions paths. The declared seed keeps the plain name."""
    stem = name if seed == declared_seed else seeded_name(name, seed)
    results_dir = Path(results_dir)
    return results_dir / f"{stem}_metrics.json", results_dir / f"{stem}_predictions_val.csv"


def check_run(metrics: dict, train_file: str, settings: dict) -> None:
    """Refuse a run on other training data, other settings, or an unhealthy one."""
    # A file written before the field existed (B1) could only have trained on Bitext.
    found = metrics["train_file"] if "train_file" in metrics else BITEXT_TRAIN
    if found != train_file:
        raise ValueError(f"train_file is {found!r}, expected {train_file!r}")
    if metrics.get("settings") != settings:
        raise ValueError("settings differ from the schedule with this seed")
    if (metrics.get("health") or {}).get("healthy") is not True:
        raise ValueError("the run is not healthy: it goes to Ricardo, it is not dropped")


def _scores(predictions: pd.DataFrame) -> dict:
    all_scores = metrics(predictions)
    synthetic, probes = all_scores["synthetic_val"], all_scores["synthetic_val_probes"]
    return {
        "accuracy": synthetic["accuracy"],
        "macro_f1": synthetic["macro_f1"],
        "off_list_auroc": synthetic["off_list_auroc"],
        "probes_right": probes["right"],
        "probes_rows": probes["rows"],
    }


def baseline_cell(predictions: pd.DataFrame) -> dict:
    rows = predictions[(predictions["set"] == "synthetic_val") & (predictions["gold"] != "")]
    interval = bootstrap_macro_f1_ci(rows["gold"], rows["predicted"])
    return {**_scores(predictions), "ci95": interval["ci95"]}


def seed_cell(predictions: pd.DataFrame, baseline_predictions: pd.DataFrame) -> dict:
    block = vs_baseline(predictions, baseline_predictions)
    macro_f1, p_value = block["distilbert"]["macro_f1"], block["mcnemar"]["p_value"]
    return {
        **_scores(predictions),
        "macro_f1": macro_f1,
        "ci95": block["distilbert"]["ci95"],
        "mcnemar": block["mcnemar"],
        "layer1_pass": macro_f1 > block["baseline"]["macro_f1"] and p_value < P_LEVEL,
    }


def _mean_sd(values: list[float]) -> dict:
    sd = statistics.stdev(values) if len(values) > 1 else None
    return {"mean": round(statistics.fmean(values), 4), "sd": None if sd is None else round(sd, 4)}


def summary(cells: dict[int, dict], declared_seed: int) -> dict:
    out = {f: _mean_sd([c[f] for c in cells.values()]) for f in SUMMARY_FIELDS}
    others = [c for seed, c in cells.items() if seed != declared_seed]
    passing = sum(c["layer1_pass"] for c in others)
    if not cells[declared_seed]["layer1_pass"]:
        verdict = "miss"
    elif passing * 2 >= len(others):
        verdict = "pass"
    else:
        verdict = "fragile"
    return {**out, "others_passing": passing, "others": len(others), "verdict": verdict}


def layer2(llm_macro_f1: float, declared_macro_f1: float, mean_macro_f1: float) -> dict:
    gap = round((llm_macro_f1 - declared_macro_f1) * 100, 2)
    return {
        "gap_points": gap,
        "band": band(gap),
        "gap_points_mean_seeds": round((llm_macro_f1 - mean_macro_f1) * 100, 2),
    }


def _undeclared_seeded_files(results_dir: Path, name: str, seeds: list[int]) -> list[str]:
    pattern = re.compile(rf"^{re.escape(name)}_seed(\d+)_(metrics\.json|predictions_val\.csv)$")
    found = []
    for path in sorted(results_dir.iterdir()):
        match = pattern.match(path.name)
        if match and int(match.group(1)) not in seeds:
            found.append(path.name)
    return found


def build_table(results_dir: str | Path, config_path: str | Path, seeds_path: str | Path) -> dict:
    results_dir = Path(results_dir)
    declared = load_seeds(seeds_path)
    seeds, declared_seed = declared["seeds"], declared["declared_seed"]
    config = load_config(config_path)
    meta = json.loads((results_dir / "llm_val_meta.json").read_text(encoding="utf-8"))
    llm = {"model": meta["model"], "macro_f1": meta["metrics"]["macro_f1"]}

    rows = {}
    for key, (train_file, baseline_name, name) in ROWS.items():
        extra = _undeclared_seeded_files(results_dir, name, seeds)
        if extra:
            raise ValueError(f"{name}: files for a seed the item did not declare: {extra}")
        baseline_metrics_path = results_dir / f"{baseline_name}_metrics.json"
        baseline_train = json.loads(baseline_metrics_path.read_text(encoding="utf-8")).get(
            "train_file"
        )
        if baseline_train != train_file:
            raise ValueError(
                f"{baseline_metrics_path.name}: train_file is {baseline_train!r}, "
                f"expected {train_file!r}"
            )
        baseline = read_predictions(results_dir / f"{baseline_name}_predictions_val.csv")
        cells = {}
        for seed in seeds:
            metrics_path, predictions_path = run_files(results_dir, name, seed, declared_seed)
            for path in (metrics_path, predictions_path):
                if not path.exists():
                    raise ValueError(f"{key}: seed {seed} is missing {path.name}")
            recorded = json.loads(metrics_path.read_text(encoding="utf-8"))
            check_run(recorded, train_file, with_seed(config, seed))
            cells[seed] = {
                **seed_cell(read_predictions(predictions_path), baseline),
                "train_file_recorded": "train_file" in recorded,
            }
        rolled = summary(cells, declared_seed)
        rows[key] = {
            "train_file": train_file,
            "baseline": baseline_cell(baseline),
            "distilbert": {str(seed): cell for seed, cell in cells.items()},
            "summary": rolled,
            "layer2": layer2(
                llm["macro_f1"], cells[declared_seed]["macro_f1"], rolled["macro_f1"]["mean"]
            ),
        }
    m4_key = next(k for k, row in rows.items() if row["train_file"] == declared["m4_row"])
    return {
        "seeds": seeds,
        "declared_seed": declared_seed,
        "m4_row": declared["m4_row"],
        "m3_layer1": rows[m4_key]["summary"]["verdict"],
        "llm": llm,
        "rows": rows,
        "notes": NOTES,
    }


def write_table(table: dict, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
