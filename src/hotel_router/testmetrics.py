"""M4 E1: every test metric, from the saved prediction files. Never opens a test file."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from hotel_router.calibration import expected_calibration_error, threshold_performance
from hotel_router.compare import band, bootstrap_macro_f1_ci, mcnemar_exact
from hotel_router.frozen import frozen
from hotel_router.labels import INTENTS
from hotel_router.testrun import SEEDS, TOKENS, Refused

GROUPS = {
    "bookings": (
        "book_hotel",
        "cancel_hotel_reservation",
        "change_hotel_reservation",
        "check_hotel_reservation",
    ),
    "prices_offers": ("check_hotel_prices", "check_hotel_offers", "redeem_points"),
    "billing": ("invoices", "get_refund", "cancellation_fees"),
    "front_desk": (
        "check_in",
        "check_out",
        "store_luggage",
        "book_parking_space",
        "shuttle_service",
        "bring_pets",
    ),
    "hotel_info": ("check_hotel_facilities", "check_menu", "host_event"),
    "talk_to_person": ("customer_service", "human_agent", "file_complaint", "leave_review"),
}
_GROUP_OF = {intent: group for group, intents in GROUPS.items() for intent in intents}
KEPT_AS = ("change_hotel_reservation", "cancel_hotel_reservation")
SCHEMES = ("equal_mass_10", "equal_width_15")
NOTES = (
    "Test messages and their labels were written by Claude.",
    "The LLM got the intent definitions that guided the test messages and labels.",
    "The added training data of DistilBERT and of the baseline came from the same labelling guide.",
    "The test set has fewer short and casual messages than validation.",
    "The CI on the catch rate resamples test rows with the threshold fixed, so it leaves out "
    "the threshold's own noise (fitted on 230 val rows).",
)


def _r(value) -> float:
    return round(float(value), 4)


def _ci(n: int, statistic) -> list[float] | None:
    """Percentile 95% interval of statistic(row indices) over resampled rows."""
    rng = np.random.default_rng(frozen.bootstrap_seed)
    samples = [statistic(rng.integers(0, n, n)) for _ in range(frozen.bootstrap_resamples)]
    samples = [s for s in samples if s is not None]
    if not samples:
        return None
    return [_r(v) for v in np.percentile(samples, [2.5, 97.5])]


def _right(rows: pd.DataFrame) -> np.ndarray:
    return (rows["predicted"] == rows["gold"]).to_numpy()


def _macro_f1(gold, predicted, labels) -> float:
    return float(f1_score(gold, predicted, labels=labels, average="macro", zero_division=0))


def _scores(rows: pd.DataFrame) -> dict:
    """Accuracy, and macro-F1 over the intents these rows hold."""
    if not len(rows):
        return {"accuracy": None, "macro_f1": None}
    return {
        "accuracy": _r(accuracy_score(rows["gold"], rows["predicted"])),
        "macro_f1": _r(_macro_f1(rows["gold"], rows["predicted"], sorted(set(rows["gold"])))),
    }


def _per_intent(rows: pd.DataFrame) -> dict:
    options = {"labels": list(INTENTS), "average": None, "zero_division": 0}
    recall = recall_score(rows["gold"], rows["predicted"], **options)
    f1 = f1_score(rows["gold"], rows["predicted"], **options)
    return {i: {"recall": _r(r), "f1": _r(f)} for i, r, f in zip(INTENTS, recall, f1, strict=True)}


def _headline(rows: pd.DataFrame) -> dict:
    right = _right(rows)
    macro = bootstrap_macro_f1_ci(
        rows["gold"], rows["predicted"], frozen.bootstrap_resamples, frozen.bootstrap_seed
    )
    return {
        "rows": len(rows),
        "accuracy": _r(right.mean()),
        "accuracy_ci95": _ci(len(rows), lambda i: right[i].mean()),
        "macro_f1": macro["macro_f1"],
        "macro_f1_ci95": macro["ci95"],
        "f1_per_intent": {i: v["f1"] for i, v in _per_intent(rows).items()},
    }


def _group_scores(rows: pd.DataFrame) -> dict:
    gold = rows["gold"].map(_GROUP_OF)
    predicted = rows["predicted"].map(_GROUP_OF).fillna("")  # an invalid answer: no group
    return {
        "accuracy": _r(accuracy_score(gold, predicted)),
        "macro_f1": _r(_macro_f1(gold, predicted, list(GROUPS))),
    }


def _auroc(confidence: np.ndarray, off: np.ndarray) -> float | None:
    """Off-list is the positive class; a less confident prediction should mean off-list."""
    if off.all() or not off.any():
        return None
    return float(roc_auc_score(off, 1 - confidence))


def _off_list(rows: pd.DataFrame, threshold: float) -> dict:
    """rows: the synthetic test with confidence and off_list_kind."""
    confidence = rows["confidence"].to_numpy(dtype=float)
    off = (rows["gold"] == "").to_numpy()
    counts = threshold_performance(confidence, ~off, _right(rows), threshold)
    caught = off & (confidence < threshold)
    kept_wrongly = rows[off & (confidence >= threshold) & rows["predicted"].isin(KEPT_AS)]
    n_in = int((~off).sum())
    auroc = _auroc(confidence, off)
    return {
        "rows": len(rows),
        "off_list_rows": int(off.sum()),
        "threshold": threshold,
        "auroc": None if auroc is None else _r(auroc),
        "auroc_ci95": _ci(len(rows), lambda i: _auroc(confidence[i], off[i])),
        **{k: _r(v) if k.endswith("_pct") else v for k, v in counts.items()},
        "off_list_caught_ci95": _ci(
            len(rows), lambda i: 100 * caught[i].sum() / off[i].sum() if off[i].any() else None
        ),
        "in_list_to_reception_pct": _r(100 * counts["in_list_to_reception"] / n_in)
        if n_in
        else None,
        "kept_as_change_or_cancel": {
            str(kind): int(n)
            for kind, n in kept_wrongly["off_list_kind"].value_counts().sort_index().items()
        },
    }


def _calibration(rows: pd.DataFrame) -> dict:
    before = rows["confidence_raw"].to_numpy(dtype=float)
    after = rows["confidence"].to_numpy(dtype=float)
    right = _right(rows)
    out = {"rows": len(rows)}
    for scheme in SCHEMES:

        def ece(confidence, index, scheme=scheme):
            return expected_calibration_error(confidence[index], right[index], scheme)

        every = slice(None)
        blocks = {"before": ece(before, every), "after": ece(after, every)}
        gap = blocks["after"]["ece"] - blocks["before"]["ece"]
        out[scheme] = {
            **{
                name: {
                    "ece": _r(block["ece"]),
                    "bins": [
                        {k: _r(v) if isinstance(v, float) else v for k, v in b.items()}
                        for b in block["bins"]
                    ],
                }
                for name, block in blocks.items()
            },
            "after_minus_before": _r(gap),
            # paired: both ECEs are computed on the same resampled rows
            "ci95": _ci(len(rows), lambda i: ece(after, i)["ece"] - ece(before, i)["ece"]),
        }
    return out


def _seeds(synthetic: pd.DataFrame, calibration: dict) -> dict:
    per_seed, exact = {}, []
    for seed in SEEDS:
        rows = synthetic[synthetic["seed"] == seed]
        entry = calibration[str(seed)]
        temperature = frozen.temperature_t if seed == 42 else entry["temperature"]
        threshold = frozen.distilbert_threshold if seed == 42 else entry["threshold"]
        inside = rows[rows["gold"] != ""]
        confidence = rows["confidence"].to_numpy(dtype=float)
        off = (rows["gold"] == "").to_numpy()
        auroc = _auroc(confidence, off)
        values = {
            "macro_f1": _macro_f1(inside["gold"], inside["predicted"], list(INTENTS)),
            "accuracy": float(_right(inside).mean()),
            "auroc": np.nan if auroc is None else auroc,
            "ece": expected_calibration_error(
                inside["confidence"].to_numpy(dtype=float), _right(inside), "equal_mass_10"
            )["ece"],
            "off_list_caught_pct": threshold_performance(confidence, ~off, _right(rows), threshold)[
                "off_list_caught_pct"
            ],
        }
        exact.append(values)
        per_seed[str(seed)] = {
            "temperature": temperature,
            "threshold": threshold,
            **{k: None if np.isnan(v) else _r(v) for k, v in values.items()},
        }
    table = pd.DataFrame(exact)
    summary = {
        name: {k: None if np.isnan(v) else _r(v) for k, v in values.items()}
        for name, values in (("mean", table.mean()), ("sd", table.std(ddof=1)))
    }
    return {"per_seed": per_seed, **summary}


def _probes(rows: pd.DataFrame) -> dict:
    right = pd.Series(_right(rows), index=rows.index)
    return {
        str(word): {"right": int(part.sum()), "wrong": int((~part).sum())}
        for word, part in right.groupby(rows["shortcut"])
    }


def _number(column: pd.Series) -> pd.Series:
    """Empty means missing, never zero."""
    return pd.to_numeric(column.replace("", None))


def _llm(rows: pd.DataFrame) -> dict:
    out = {"rows": len(rows), "invalid": int((rows["predicted"] == "").sum())}
    cost = _number(rows["cost_usd"])
    out["cost_usd"] = round(float(cost.sum()), 6) if cost.notna().any() else None
    out["calls_without_cost"] = int(cost.isna().sum())
    for name in (*TOKENS, "tries"):
        values = _number(rows[name])
        out[name] = int(values.sum()) if values.notna().any() else None
    out["calls_without_tokens"] = int(_number(rows["total_tokens"]).isna().sum())
    seconds = _number(rows["response_seconds"]).to_numpy(dtype=float)
    out["total_seconds"] = _r(seconds.sum())
    out["median_seconds"] = _r(np.median(seconds))
    out["p95_seconds"] = _r(np.percentile(seconds, 95))
    return out


def _with_extra(distil: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """The extra columns beside the DistilBERT rows: the two files match line for line."""
    distil = distil.reset_index(drop=True).astype({"seed": int, "confidence": float})
    extra = extra.reset_index(drop=True)
    if (
        len(distil) != len(extra)
        or (distil["set"] != extra["set"]).any()
        or (distil["seed"] != extra["seed"].astype(int)).any()
    ):
        raise Refused(
            f"extra file does not match the DistilBERT file: {len(extra)} and {len(distil)} rows"
        )
    near = extra["near"].astype(str)
    if not near.isin(["True", "False"]).all():
        raise Refused("extra file: near is not True or False")
    return distil.assign(
        confidence_raw=extra["confidence_raw"].astype(float),
        near=near == "True",
        off_list_kind=extra["off_list_kind"],
    )


def _aligned(base: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """The baseline rows must be the DistilBERT rows, in the same order."""
    base = base.reset_index(drop=True).astype({"confidence": float})
    columns = ["set", "text", "gold"]
    if len(base) != len(ours) or (base[columns].to_numpy() != ours[columns].to_numpy()).any():
        raise Refused(
            f"baseline rows do not match the DistilBERT rows: {len(base)} and {len(ours)}"
        )
    return base


def _join_llm(llm: pd.DataFrame, in_list: pd.DataFrame) -> pd.DataFrame:
    """The LLM rows in the order of `in_list`, matched one to one by (set, text)."""
    keys = ["set", "text"]
    both = in_list[[*keys, "gold"]].merge(llm, on=keys, how="left", suffixes=("", "_llm"))
    if (
        llm.duplicated(keys).any()
        or in_list.duplicated(keys).any()
        or len(llm) != len(in_list)
        or both["predicted"].isna().any()
        or (both["gold"] != both["gold_llm"]).any()
    ):
        raise Refused(
            f"LLM rows do not match one to one: {len(llm)} rows, {len(in_list)} in-list rows"
        )
    return both


def compute_metrics(distil, base, llm, extra, calibration) -> dict:
    """Everything in m4_metrics.json, from the prediction tables and the seed calibration."""
    distil = _with_extra(distil, extra)
    ours = distil[distil["seed"] == 42].reset_index(drop=True)
    base = _aligned(base, ours)
    synthetic = ours["set"] == "synthetic_test"
    in_list = synthetic & (ours["gold"] != "")
    probes = ours["set"] == "synthetic_test_probes"
    bitext = ours["set"] == "bitext_test"

    models = {"distilbert": ours, "baseline": base}
    systems = {name: rows[in_list].reset_index(drop=True) for name, rows in models.items()}
    systems["llm"] = _join_llm(llm, systems["distilbert"])
    near = systems["distilbert"]["near"].to_numpy()

    headline = {name: _headline(rows) for name, rows in systems.items()}
    test = mcnemar_exact(_right(systems["distilbert"]), _right(systems["baseline"]))
    gap = 100 * (
        _macro_f1(systems["llm"]["gold"], systems["llm"]["predicted"], list(INTENTS))
        - _macro_f1(
            systems["distilbert"]["gold"], systems["distilbert"]["predicted"], list(INTENTS)
        )
    )

    def near_block(mask: np.ndarray) -> dict:
        return {
            "rows": int(mask.sum()),
            "intents": int(systems["distilbert"][mask]["gold"].nunique()),
            **{name: _scores(rows[mask]) for name, rows in systems.items()},
        }

    synthetic_base = base[synthetic].assign(off_list_kind=ours[synthetic]["off_list_kind"])
    return {
        "rows": {
            "in_list": int(in_list.sum()),
            "off_list": int((synthetic & (ours["gold"] == "")).sum()),
            "probes": int(probes.sum()),
            "bitext_test": int(bitext.sum()),
        },
        "bootstrap": {"resamples": frozen.bootstrap_resamples, "seed": frozen.bootstrap_seed},
        "headline": headline,
        "near_split": {"near": near_block(near), "not_near": near_block(~near)},
        "per_intent": {
            "rows": int((in_list | probes).sum()),
            **{name: _per_intent(rows[in_list | probes]) for name, rows in models.items()},
            "llm": None,  # the LLM was not sent the probes; its per-intent F1 is in headline
        },
        "groups": {name: _group_scores(rows) for name, rows in systems.items()},
        "comparisons": {
            "distilbert_vs_baseline": {
                "only_distilbert_right": test["only_a_right"],
                "only_baseline_right": test["only_b_right"],
                "p_value": test["p_value"],
            },
            "llm_minus_distilbert": {"macro_f1_points": round(gap, 2), "band": band(gap)},
        },
        "seeds": _seeds(distil[distil["set"] == "synthetic_test"], calibration),
        "calibration": _calibration(systems["distilbert"]),
        "off_list": {
            "distilbert": _off_list(ours[synthetic], frozen.distilbert_threshold),
            "baseline": _off_list(synthetic_base, frozen.baseline_threshold),
        },
        "probes": {**{n: _probes(rows[probes]) for n, rows in models.items()}, "llm": None},
        "bitext_test": {
            name: {
                "rows": int(bitext.sum()),
                "accuracy": _r(_right(rows[bitext]).mean()),
                "macro_f1": _r(
                    _macro_f1(rows[bitext]["gold"], rows[bitext]["predicted"], list(INTENTS))
                ),
            }
            for name, rows in models.items()
        },
        "llm": _llm(systems["llm"]),
        "notes": list(NOTES),
    }


def with_m4(report: dict, metrics: dict, run: dict) -> dict:
    """The data report with an `m4` key; every other key stays."""
    calibration = metrics["calibration"]["equal_mass_10"]
    return {
        **report,
        "m4": {
            "rows": run["rows"],
            "scorer_commit": run["commit"],
            "headline": {
                name: {k: v[k] for k in ("accuracy", "macro_f1", "macro_f1_ci95")}
                for name, v in metrics["headline"].items()
            },
            "mcnemar_p": metrics["comparisons"]["distilbert_vs_baseline"]["p_value"],
            "llm_minus_distilbert": metrics["comparisons"]["llm_minus_distilbert"],
            "ece_before": calibration["before"]["ece"],
            "ece_after": calibration["after"]["ece"],
            "off_list": {
                name: {k: v[k] for k in ("auroc", "off_list_caught_pct")}
                for name, v in metrics["off_list"].items()
            },
        },
    }
