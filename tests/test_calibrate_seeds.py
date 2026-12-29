"""M4 E1: temperature and threshold for seeds 42-46. Made-up rows, a fake model, val only."""

import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from hotel_router.calibration import fit_temperature, keep_threshold, scaled_confidence
from hotel_router.labels import INTENTS

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts/15_calibrate_seeds.py"

spec = importlib.util.spec_from_file_location("calibrate_seeds", SCRIPT)
seeds_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seeds_script)

SEEDS = (42, 43, 44, 45, 46)
ROWS = 40
IN_LIST = 30


def fake_logits() -> torch.Tensor:
    logits = torch.zeros((ROWS, len(INTENTS)), dtype=torch.float64)
    for row in range(ROWS):
        logits[row, row % len(INTENTS)] = 4.0 + row / 10
    return logits


def gold_intents() -> list[str]:
    """Every seventh in-list row is wrong, so the fit has a finite T; the last rows are off-list."""
    in_list = [INTENTS[(row + (row % 7 == 0)) % len(INTENTS)] for row in range(IN_LIST)]
    return in_list + [""] * (ROWS - IN_LIST)


def expected_values() -> tuple[float, float]:
    logits = fake_logits()
    gold = torch.tensor([INTENTS.index(g) for g in gold_intents()[:IN_LIST]])
    temperature = fit_temperature(logits[:IN_LIST], gold)["temperature"]
    _, confidence = scaled_confidence(logits[:IN_LIST], temperature)
    return round(temperature, 6), round(keep_threshold(confidence), 6)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    results, models, out = tmp_path / "results", tmp_path / "models", tmp_path / "out"
    results.mkdir()
    predicted = [INTENTS[row % len(INTENTS)] for row in range(ROWS)]
    frame = pd.DataFrame(
        {
            "text": [f"made-up {row}" for row in range(ROWS)],
            "gold": gold_intents(),
            "predicted": predicted,
            "set": "synthetic_val",
        }
    )
    for seed in SEEDS:
        suffix = "" if seed == 42 else f"_seed{seed}"
        frame.to_csv(results / f"distilbert_varied{suffix}_predictions_val.csv", index=False)
        model = models / f"distilbert_varied_seed{seed}"
        model.mkdir(parents=True)
        (model / "model.safetensors").write_bytes(f"weights {seed}".encode())

    temperature, threshold = expected_values()
    fake = dataclasses.replace(
        seeds_script.frozen, temperature_t=temperature, distilbert_threshold=threshold
    )
    monkeypatch.setattr(seeds_script, "frozen", fake)
    monkeypatch.setattr(seeds_script, "compute_logits", lambda *args: fake_logits())
    return results, models, out


def run(dirs) -> int:
    results, models, out = dirs
    return seeds_script.main(
        ["--model-root", str(models), "--results-dir", str(results), "--out-dir", str(out)]
    )


def output(dirs) -> Path:
    return dirs[2] / "m4_seed_calibration.json"


def test_writes_five_seeds(dirs):
    assert run(dirs) == 0
    written = json.loads(output(dirs).read_text())
    assert list(written) == [str(seed) for seed in SEEDS]
    temperature, threshold = expected_values()
    for seed in SEEDS:
        assert written[str(seed)] == {
            "temperature": temperature,
            "threshold": threshold,
            "converged": True,
            "rows_matching": ROWS,
            "rows": ROWS,
            "weights_sha256": hashlib.sha256(f"weights {seed}".encode()).hexdigest(),
        }


@pytest.mark.parametrize("field", ["temperature_t", "distilbert_threshold"])
def test_seed42_must_match_frozen(dirs, monkeypatch, field):
    changed = getattr(seeds_script.frozen, field) + 0.000001
    fake = dataclasses.replace(seeds_script.frozen, **{field: changed})
    monkeypatch.setattr(seeds_script, "frozen", fake)
    assert run(dirs) == 1
    assert not output(dirs).exists()


def test_low_agreement_writes_nothing(dirs):
    path = dirs[0] / "distilbert_varied_seed46_predictions_val.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    frame.loc[0, "predicted"] = INTENTS[-1]  # 39/40 = 97.5%, under 99%
    frame.to_csv(path, index=False)
    assert run(dirs) == 1
    assert not output(dirs).exists()


def test_refuses_to_overwrite(dirs, monkeypatch):
    output(dirs).parent.mkdir()
    output(dirs).write_text("first run\n")
    monkeypatch.setattr(seeds_script, "compute_logits", lambda *args: pytest.fail("model read"))
    assert run(dirs) == 1
    assert output(dirs).read_text() == "first run\n"
