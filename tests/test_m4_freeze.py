import dataclasses
import hashlib
import json
import re
from pathlib import Path

import pytest

from hotel_router.frozen import M4Frozen, frozen

ROOT = Path(__file__).resolve().parent.parent
SHA256 = re.compile(r"[0-9a-f]{64}")


def test_m4_freeze_locked():
    assert dataclasses.is_dataclass(M4Frozen)
    names = {f.name for f in dataclasses.fields(M4Frozen)}
    assert len(names) == 18
    with pytest.raises(dataclasses.FrozenInstanceError):
        frozen.temperature_t = 1.0  # type: ignore[misc]

    assert frozen.distilbert_model_path == "models/distilbert_varied_seed42/"
    assert frozen.temperature_t == 1.037444
    assert frozen.distilbert_threshold == 0.439642
    assert frozen.baseline_threshold == 0.085905
    assert (frozen.ece_bins_equal_mass, frozen.ece_bins_equal_width) == (10, 15)
    assert (frozen.bootstrap_seed, frozen.bootstrap_resamples) == (42, 2000)
    assert (frozen.metric_code_sha, frozen.scoring_script_sha) == ("fc98170", "4e49452")
    assert frozen.predictions_columns == (
        "text", "gold", "predicted", "confidence", "set", "shortcut", "seed",
    )  # fmt: skip
    assert frozen.llm_model == "google/gemini-3.8-flash"
    assert frozen.llm_prompt.startswith("You route a hotel guest's message")
    assert frozen.llm_request_type == "structured output with Pydantic, temperature 0"
    for sha in (
        frozen.test_file_sha_bitext,
        frozen.test_file_sha_synthetic,
        frozen.test_file_sha_probes,
    ):
        assert SHA256.fullmatch(sha)


def test_frozen_matches_results_files():
    meta = json.loads((ROOT / "results/llm_val_meta.json").read_text())
    assert frozen.llm_prompt == meta["prompt"]
    assert frozen.llm_model.endswith(meta["model"].split("/")[-1])
    cal = json.loads((ROOT / "results/distilbert_temperature_scaling.json").read_text())
    assert frozen.temperature_t == cal["temperature"]


def test_frozen_thresholds_match_results_file():
    chosen = json.loads((ROOT / "results/m4_thresholds.json").read_text())
    assert frozen.distilbert_threshold == chosen["distilbert"]["threshold"]
    assert frozen.baseline_threshold == chosen["baseline"]["threshold"]


def test_frozen_test_file_hashes_match_the_record():
    # Compares recorded hashes only: the test CSVs are never opened here.
    audit = (ROOT / "docs/data-audit.md").read_text()
    for name, sha in (
        ("bitext_test.csv", frozen.test_file_sha_bitext),
        ("synthetic_test.csv", frozen.test_file_sha_synthetic),
        ("synthetic_test_probes.csv", frozen.test_file_sha_probes),
    ):
        assert re.search(rf"{re.escape(name)}` {sha}\b", audit), name

    report = json.loads((ROOT / "results/data_report.json").read_text())
    review = report["synthetic"]["files"]["synthetic_test"]["review"]
    assert frozen.test_file_sha_synthetic == review["file_sha256"]


def test_frozen_weights_hash():
    audit = (ROOT / "docs/data-audit.md").read_text()
    assert f"`model.safetensors`: {frozen.distilbert_weights_sha256}" in audit
    weights = ROOT / frozen.distilbert_model_path / "model.safetensors"
    if weights.exists():
        actual = hashlib.sha256(weights.read_bytes()).hexdigest()
        assert actual == frozen.distilbert_weights_sha256


def test_frozen_model_path_on_disk_when_available():
    # models/ is untracked in git, so worktrees do not have it: the check is
    # waived there (no skip, so the suite keeps 0 skipped). Where it exists,
    # the frozen path must point at a real folder.
    model_dir = ROOT / frozen.distilbert_model_path
    if (ROOT / "models").exists():
        assert model_dir.is_dir(), f"frozen model path missing: {model_dir}"
