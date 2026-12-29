"""Independent re-score of a model run: plain pandas + sklearn, no import from hotel_router.

Usage: rescore.py <out-dir> <captured-stdout> <committed-metrics.json> [baseline|distilbert]

Recomputes accuracy / macro-F1 / probes / off-list AUROC from
<out-dir>/<model>_predictions_val.csv and compares them with (a) the summary lines in the
captured stdout and (b) the committed metrics file.
Definitions mirror src/hotel_router/baseline.py (_intent_scores, metrics): synthetic_val rows
with an empty gold are off-list and left out of accuracy/F1; macro-F1 runs over the 23 intents
(every non-empty gold label in the file) with zero_division=0; values rounded to 4 places.
Scope: this checks the metric arithmetic and that the written csv agrees with the printed and
committed numbers. It does not re-fit the model, so a bug in training or prediction that is
committed together with regenerated results is not caught here (cmp against results/ catches it
only while results/ is unchanged).
Reads val files' output only; prints counts and numbers, never message text.
"""

import json
import os
import re
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

out_dir, stdout_path, committed_path = sys.argv[1:4]
model = sys.argv[4] if len(sys.argv) > 4 else "baseline"
predictions = f"{out_dir}/{model}_predictions_val.csv"
if not os.path.exists(predictions):
    print(f"::error title=Re-score::{model}_predictions_val.csv was not written")
    sys.exit(1)
df = pd.read_csv(predictions, dtype=str, keep_default_na=False)
df["confidence"] = df["confidence"].astype(float)
labels = sorted(set(df["gold"]) - {""})
assert len(labels) == 23, f"expected 23 intents in gold, found {len(labels)}"


def scores(rows):
    f1 = f1_score(rows["gold"], rows["predicted"], labels=labels, average="macro", zero_division=0)
    return round(accuracy_score(rows["gold"], rows["predicted"]), 4), round(f1, 4)


bit = df[df["set"] == "bitext_val"]
syn = df[df["set"] == "synthetic_val"]
pro = df[df["set"] == "synthetic_val_probes"]
off = syn["gold"] == ""


def recall(rows):
    r = recall_score(rows["gold"], rows["predicted"], labels=labels, average=None, zero_division=0)
    return {i: round(float(x), 4) for i, x in zip(labels, r, strict=True)}


got = {
    "rows": (len(bit), int((~off).sum()), int(off.sum())),
    "recall_bitext": recall(bit),
    "recall_synthetic": recall(syn[~off]),
    "bitext_val": scores(bit),
    "synthetic_val": scores(syn[~off]),
    "auroc": round(roc_auc_score(off, 1 - syn["confidence"]), 4),
    "probes": (
        int((pro["gold"] == pro["predicted"]).sum()),
        int((pro["gold"] != pro["predicted"]).sum()),
        len(pro),
    ),
}

committed = json.load(open(committed_path))
want_committed = {
    "rows": (
        committed["bitext_val"]["rows"],
        committed["synthetic_val"]["in_list_rows"],
        committed["synthetic_val"]["off_list_rows"],
    ),
    "recall_bitext": committed["bitext_val"]["recall_per_intent"],
    "recall_synthetic": committed["synthetic_val"]["recall_per_intent"],
    "bitext_val": (committed["bitext_val"]["accuracy"], committed["bitext_val"]["macro_f1"]),
    "synthetic_val": (
        committed["synthetic_val"]["accuracy"],
        committed["synthetic_val"]["macro_f1"],
    ),
    "auroc": committed["synthetic_val"]["off_list_auroc"],
    "probes": tuple(committed["synthetic_val_probes"][k] for k in ("right", "wrong", "rows")),
}

text = open(stdout_path).read()
want_printed = {}
for name in ("bitext_val", "synthetic_val"):
    m = re.search(rf"^{name}: accuracy ([\d.]+), macro-F1 ([\d.]+)$", text, re.M)
    if m:
        want_printed[name] = (float(m[1]), float(m[2]))
m = re.search(r"^synthetic_val off-list AUROC: ([\d.]+)$", text, re.M)
if m:
    want_printed["auroc"] = float(m[1])
m = re.search(r"^probes: (\d+) right, (\d+) wrong of (\d+)$", text, re.M)
if m:
    want_printed["probes"] = tuple(int(x) for x in m.groups())

bad = 0
for source, want in (("printed summary", want_printed), ("committed metrics", want_committed)):
    for key, value in got.items():
        if source == "printed summary" and key in ("rows", "recall_bitext", "recall_synthetic"):
            continue
        if key not in want:
            print(f"::error title=Re-score::{key} missing from {source}")
            bad += 1
        elif want[key] != value:
            print(f"::error title=Re-score::{key}: recomputed {value} vs {source} {want[key]}")
            bad += 1
print("recomputed:", {k: v for k, v in got.items() if not k.startswith("recall")})
print("re-score OK" if not bad else f"re-score FAILED ({bad} mismatches)")
sys.exit(1 if bad else 0)
