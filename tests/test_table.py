"""M3 X1: the 2x2 table of DistilBERT seeds against the baseline."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from hotel_router.baseline import COLUMNS, metrics
from hotel_router.compare import vs_baseline
from hotel_router.distilbert import SETTING_NAMES
from hotel_router.labels import INTENTS
from hotel_router.table import (
    ROWS,
    build_table,
    check_run,
    layer2,
    seed_cell,
    summary,
    write_table,
)

SEEDS = [42, 43, 44, 45, 46]
CONFIG = {
    "model": "m",
    "revision": "r",
    "epochs": 3,
    "learning_rate": 0.0001,
    "warmup_ratio": 0.1,
    "batch_size": 16,
    "max_length": 64,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "seed": 42,
    "class_weights": None,
}


def _frame(wrong_in_list=(), wrong_off_list=(), wrong_probes=0) -> pd.DataFrame:
    """Two messages per intent, two off-list messages, 23 bitext rows, 4 probes."""
    rows = []

    def add(text, gold, predicted, confidence, set_name, shortcut=""):
        rows.append((text, gold, predicted, confidence, set_name, shortcut))

    def other(intent):
        return INTENTS[(INTENTS.index(intent) + 1) % len(INTENTS)]

    for i, intent in enumerate(INTENTS):
        add(f"bitext {intent}", intent, intent, 0.9, "bitext_val")
        for k in range(2):
            n = 2 * i + k
            predicted = other(intent) if n in wrong_in_list else intent
            add(f"synthetic {intent} {k}", intent, predicted, 0.9, "synthetic_val")
    for n in range(2):
        predicted = INTENTS[0] if n in wrong_off_list else "book_hotel"
        add(f"off list {n}", "", predicted, 0.3 + 0.65 * (n in wrong_off_list), "synthetic_val")
    for n in range(4):
        gold = INTENTS[n]
        add(
            f"probe {n}",
            gold,
            other(gold) if n < wrong_probes else gold,
            0.8,
            "synthetic_val_probes",
            "kw",
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def _wrong(*n):
    return _frame(wrong_in_list=n)


def test_seed_cell_matches_vs_baseline():
    ours, base = _wrong(0, 1), _wrong(0, 1, 2, 3, 4, 5, 6, 7)
    cell = seed_cell(ours, base)
    block = vs_baseline(ours, base)
    assert cell["macro_f1"] == block["distilbert"]["macro_f1"]
    assert cell["ci95"] == block["distilbert"]["ci95"]
    assert cell["mcnemar"] == block["mcnemar"]
    scores = metrics(ours)
    assert cell["accuracy"] == scores["synthetic_val"]["accuracy"]
    assert cell["off_list_auroc"] == scores["synthetic_val"]["off_list_auroc"]
    assert (cell["probes_right"], cell["probes_rows"]) == (4, 4)


def test_layer1_pass_needs_both():
    base = _wrong(0, 1, 2, 3, 4, 5, 6, 7)
    assert seed_cell(_wrong(), base)["layer1_pass"] is True  # 8 only-ours, p = 2/256
    higher_not_significant = seed_cell(_wrong(0, 1, 2, 3, 4, 5), base)  # 2 only-ours, p = 0.5
    assert higher_not_significant["macro_f1"] > vs_baseline(base, base)["baseline"]["macro_f1"]
    assert higher_not_significant["mcnemar"]["p_value"] >= 0.05
    assert higher_not_significant["layer1_pass"] is False
    lower_but_significant = seed_cell(base, _wrong())  # 8 only-baseline, p = 2/256
    assert lower_but_significant["mcnemar"]["p_value"] < 0.05
    assert lower_but_significant["layer1_pass"] is False


def test_summary_mean_sd():
    cells = {
        s: {
            "macro_f1": f,
            "accuracy": 0.5,
            "off_list_auroc": 0.5,
            "probes_right": 1,
            "layer1_pass": True,
        }
        for s, f in zip((42, 43, 44), (0.5, 0.6, 0.7), strict=True)
    }
    out = summary(cells, 42)
    assert out["macro_f1"] == {"mean": 0.6, "sd": 0.1}
    assert out["accuracy"] == {"mean": 0.5, "sd": 0.0}
    assert (out["others"], out["others_passing"]) == (2, 2)


def _cells(declared_passes: bool, others_passing: int) -> dict:
    flags = [declared_passes] + [True] * others_passing + [False] * (4 - others_passing)
    return {
        s: {
            "macro_f1": 0.5,
            "accuracy": 0.5,
            "off_list_auroc": 0.5,
            "probes_right": 1,
            "layer1_pass": f,
        }
        for s, f in zip(SEEDS, flags, strict=True)
    }


@pytest.mark.parametrize(
    ("declared", "others", "verdict"),
    [(True, 2, "pass"), (True, 1, "fragile"), (True, 0, "fragile"), (False, 4, "miss")],
)
def test_verdict_rules(declared, others, verdict):
    assert summary(_cells(declared, others), 42)["verdict"] == verdict


def test_layer2_band():
    out = layer2(1.0, 0.842, 0.9)
    assert out["gap_points"] == 15.8
    assert out["band"] == "miss"
    assert out["gap_points_mean_seeds"] == 10.0
    assert layer2(1.0, 0.98, 0.98)["band"] == "pass"
    assert layer2(1.0, 0.95, 0.95)["band"] == "about 5, inconclusive"


def _write_run(results: Path, name: str, seed: int, train_file: str, frame, declared=42, **over):
    stem = name if seed == declared else f"{name}_seed{seed}"
    result = {
        "train_file": train_file,
        "settings": {**CONFIG, "seed": seed},
        "health": {"healthy": True},
    }
    (results / f"{stem}_metrics.json").write_text(json.dumps({**result, **over}))
    frame.to_csv(results / f"{stem}_predictions_val.csv", index=False)


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    results = tmp_path / "results"
    results.mkdir(parents=True)
    for train_file, base_name, name in ROWS.values():
        _wrong(*range(8)).to_csv(results / f"{base_name}_predictions_val.csv", index=False)
        (results / f"{base_name}_metrics.json").write_text(json.dumps({"train_file": train_file}))
        for seed in SEEDS:
            _write_run(results, name, seed, train_file, _wrong(*range(seed - 42)))
    meta = {"model": "llm/x", "metrics": {"macro_f1": 1.0}, "prompt": "secret"}
    (results / "llm_val_meta.json").write_text(json.dumps(meta))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG))
    seeds = tmp_path / "seeds.json"
    seeds.write_text(
        json.dumps({"seeds": SEEDS, "declared_seed": 42, "m4_row": "bitext_varied_train.csv"})
    )
    return results, config, seeds


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One table for the tests that only read it: the bootstrap is the slow part."""
    results, config, seeds = _fixture(tmp_path_factory.mktemp("built"))
    return build_table(results, config, seeds)


def test_build_table_reads_the_fixture(built):
    table = built
    assert table["m3_layer1"] == table["rows"]["bitext_varied"]["summary"]["verdict"] == "pass"
    base = table["rows"]["bitext_only"]["baseline"]
    assert base["macro_f1"] == metrics(_wrong(*range(8)))["synthetic_val"]["macro_f1"]
    assert len(base["ci95"]) == 2
    assert table["llm"] == {"model": "llm/x", "macro_f1": 1.0}
    assert list(table["rows"]["bitext_only"]["distilbert"]) == [str(s) for s in SEEDS]


def test_build_table_refuses_missing_or_extra_seed(tmp_path):
    results, config, seeds = _fixture(tmp_path)
    (results / "distilbert_seed44_predictions_val.csv").unlink()
    with pytest.raises(ValueError, match="distilbert_seed44"):
        build_table(results, config, seeds)
    results, config, seeds = _fixture(tmp_path / "again")
    _write_run(results, "distilbert", 47, "bitext_train.csv", _wrong())
    with pytest.raises(ValueError, match="47"):
        build_table(results, config, seeds)


@pytest.mark.parametrize("damage", ["train_file", "setting", "unhealthy"])
def test_check_run_refuses(damage):
    run = {"train_file": "bitext_train.csv", "settings": CONFIG, "health": {"healthy": True}}
    settings = dict(CONFIG)
    check_run(run, "bitext_train.csv", settings)  # the good case passes
    if damage == "train_file":
        run["train_file"] = "bitext_varied_train.csv"
    elif damage == "setting":
        run["settings"] = {**CONFIG, "epochs": 4}
    else:
        run["health"] = {"healthy": False}
    with pytest.raises(
        ValueError,
        match={"train_file": "train_file", "setting": "settings", "unhealthy": "healthy"}[damage],
    ):
        check_run(run, "bitext_train.csv", settings)


def test_check_run_accepts_missing_train_file_as_bitext():
    run = {"settings": CONFIG, "health": {"healthy": True}}
    check_run(run, "bitext_train.csv", dict(CONFIG))
    with pytest.raises(ValueError, match="train_file"):
        check_run(run, "bitext_varied_train.csv", dict(CONFIG))


def test_check_run_refuses_null_train_file():
    run = {"train_file": None, "settings": CONFIG, "health": {"healthy": True}}
    with pytest.raises(ValueError, match="train_file"):
        check_run(run, "bitext_train.csv", dict(CONFIG))


def test_build_table_marks_unrecorded_train_file(tmp_path):
    results, config, seeds = _fixture(tmp_path)
    path = results / "distilbert_metrics.json"  # the declared seed, as an older item wrote it
    recorded = json.loads(path.read_text())
    del recorded["train_file"]
    path.write_text(json.dumps(recorded))
    table = build_table(results, config, seeds)
    cells = table["rows"]["bitext_only"]["distilbert"]
    assert cells["42"]["train_file_recorded"] is False
    assert all(cells[str(s)]["train_file_recorded"] for s in SEEDS if s != 42)
    assert all(
        c["train_file_recorded"] for c in table["rows"]["bitext_varied"]["distilbert"].values()
    )


def test_build_table_refuses_baseline_on_other_data(tmp_path):
    results, config, seeds = _fixture(tmp_path)
    (results / "baseline_metrics.json").write_text(json.dumps({"train_file": "other.csv"}))
    with pytest.raises(ValueError, match="baseline_metrics.json"):
        build_table(results, config, seeds)


def test_off_list_not_in_macro_f1():
    base = _wrong(0, 1)
    before = seed_cell(_frame(), base)
    after = seed_cell(_frame(wrong_off_list=(0, 1)), base)
    assert after["macro_f1"] == before["macro_f1"]
    assert after["accuracy"] == before["accuracy"]
    assert after["ci95"] == before["ci95"]
    assert after["off_list_auroc"] != before["off_list_auroc"]


def test_build_table_opens_only_results_and_configs(tmp_path):
    results, config, seeds = _fixture(tmp_path)
    (tmp_path / "synthetic_test.csv").write_text("text,gold\n")
    allowed = [str(results), str(config), str(seeds)]
    opened: list[str] = []
    watching = [True]

    def hook(event, args):
        if watching[0] and event == "open" and isinstance(args[0], str | Path):
            opened.append(str(args[0]))

    sys.addaudithook(hook)
    try:
        build_table(results, config, seeds)
    finally:
        watching[0] = False
    ours = [p for p in opened if p.startswith(str(tmp_path))]
    assert ours
    assert all(p.startswith(tuple(allowed)) for p in ours)
    assert not any("synthetic_test" in p for p in opened)


def test_write_table_is_byte_identical(tmp_path, built):
    table = built
    first = write_table(table, tmp_path / "a.json").read_bytes()
    second = write_table(table, tmp_path / "b.json").read_bytes()
    assert first == second
    assert first.endswith(b"\n")
    assert json.loads(first)["seeds"] == SEEDS


def test_setting_names_cover_the_fixture_config():
    assert set(CONFIG) == set(SETTING_NAMES)


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts/12_x1_table.py"
    spec = importlib.util.spec_from_file_location("x1_table_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_prints_and_writes(built, tmp_path, monkeypatch, capsys):
    script = _load_script()
    monkeypatch.setattr(script, "build_table", lambda *paths: built)
    out = tmp_path / "x1_table.json"
    assert script.main(["--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["seeds"] == SEEDS
    for key, row in built["rows"].items():
        assert key in printed
        assert f"verdict {row['summary']['verdict']}" in printed
    assert "baseline" in printed and "distilbert" in printed
    for key, row in built["rows"].items():
        cell = row["distilbert"]["42"]
        mean, sd = row["summary"]["macro_f1"]["mean"], row["summary"]["macro_f1"]["sd"]
        assert (
            f"{key} distilbert: macro-F1 {mean} +/- {sd} over 5 seeds; seed 42: "
            f"macro-F1 {cell['macro_f1']}, CI [" in printed
        )
    assert printed.rstrip().splitlines()[-1] == f"m3_layer1: {built['m3_layer1']}"


def test_script_exits_1_on_a_bad_run(tmp_path, monkeypatch, capsys):
    script = _load_script()

    def refuse(*paths):
        raise ValueError("seed 44 is missing")

    monkeypatch.setattr(script, "build_table", refuse)
    assert script.main(["--out", str(tmp_path / "t.json")]) == 1
    assert "seed 44 is missing" in capsys.readouterr().out
    assert not (tmp_path / "t.json").exists()
