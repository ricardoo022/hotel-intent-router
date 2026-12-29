"""Fine-tune DistilBERT and score it on the validation sets (plan M3, B1).

The schedule is read from the config file and the model after the last epoch is kept.
Reads only the training file (--train-file, default bitext_train), bitext_val,
synthetic_val and synthetic_val_probes (never a test file), plus the validation
predictions and metrics of the baseline (--baseline-name) to compare against; that
baseline must have been trained on the same file with the same number of rows.

Writes {name}_metrics.json and {name}_predictions_val.csv to the output folder (--name,
default distilbert; the committed names are reserved for their training file) and the
trained model to the model folder. Exits 1 if training is unhealthy; a run that turns NaN
writes nothing.

Usage: uv run python scripts/05_train_distilbert.py
"""

import argparse
import json
from pathlib import Path

from hotel_router.baseline import TRAIN_FILE, name_problem
from hotel_router.distilbert import (
    DEFAULT_NAME,
    load_config,
    load_seeds,
    run,
    seeded_name,
    with_seed,
    write_outputs,
)

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--config", type=Path, default=ROOT / "configs/distilbert_b1.json")
    args.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args.add_argument("--baseline-dir", type=Path, default=ROOT / "results")
    args.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args.add_argument(
        "--model-dir", type=Path, help="default: models/{name}_seed42, or models/{name}_seed{N}"
    )
    args.add_argument("--seed", type=int, help="train with this seed; must be in --seeds-file")
    args.add_argument("--seeds-file", type=Path, default=ROOT / "configs/x1_seeds.json")
    args.add_argument("--device", choices=("mps", "cpu"), help="default: mps if available")
    args.add_argument("--train-file", default=TRAIN_FILE)
    args.add_argument("--name", default=DEFAULT_NAME, help="prefix of the output files")
    args.add_argument("--baseline-name", default="baseline")
    a = args.parse_args()
    if problem := name_problem(a.name, a.train_file, other_model="baseline"):
        args.error(problem)
    config = load_config(a.config)
    name, model_default = a.name, f"models/{a.name}_seed42"
    if a.seed is not None:
        if a.seed not in load_seeds(a.seeds_file)["seeds"]:
            args.error(f"--seed {a.seed} is not in {a.seeds_file}")
        if a.seed == config["seed"]:
            args.error(f"--seed {a.seed} is the config's own seed: that run has the plain name")
        name = seeded_name(a.name, a.seed)
        config = with_seed(config, a.seed)
        model_default = f"models/{name}"
    model_dir = a.model_dir or ROOT / model_default

    def log(line: str) -> None:
        print(line, flush=True)

    result = run(
        config,
        a.processed_dir,
        a.baseline_dir,
        a.device,
        log,
        train_file=a.train_file,
        baseline_name=a.baseline_name,
    )
    m = result.metrics
    health = m["health"]
    if not health["no_nan"]:  # nothing was scored, so nothing is written
        print(f"health report: {json.dumps(health)}")
        print("\nTRAINING UNHEALTHY: failed no_nan; nothing was written")
        return 1
    for path in write_outputs(result, a.out_dir, model_dir, name):
        print(f"wrote {path}")

    for name in ("bitext_val", "synthetic_val"):
        print(f"{name}: accuracy {m[name]['accuracy']}, macro-F1 {m[name]['macro_f1']}")
    vs = m["vs_baseline"]
    for label, key in (("DistilBERT", "distilbert"), ("baseline", "baseline")):
        print(f"{label} macro-F1 {vs[key]['macro_f1']}, 95% CI {vs[key]['ci95']}")
    print(f"synthetic_val off-list AUROC: {m['synthetic_val']['off_list_auroc']}")
    p = m["synthetic_val_probes"]
    print(f"probes: {p['right']} right, {p['wrong']} wrong of {p['rows']}")
    test = vs["mcnemar"]
    print(
        f"McNemar exact p = {test['p_value']:.3g} (only DistilBERT right: "
        f"{test['only_distilbert_right']}, only baseline right: {test['only_baseline_right']})"
    )
    print(f"\n{'recall per intent':<28}{'baseline':>10}{'DistilBERT':>12}")
    for intent, recall in vs["recall_per_intent"].items():
        print(f"{intent:<28}{recall['baseline']:>10.2f}{recall['distilbert']:>12.2f}")

    if not health["healthy"]:
        failed = [name for name, ok in health.items() if name != "healthy" and not ok]
        print(f"\nTRAINING UNHEALTHY: failed {', '.join(failed)}")
        return 1
    print("\ntraining healthy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
