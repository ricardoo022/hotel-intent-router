"""M3 B1: the DistilBERT pipeline, run end to end on a tiny model on CPU.

The tiny model is a 2-layer DistilBERT with random weights and a word vocabulary built
from the training texts, saved to a local folder and named in the config the way the
real model is. Nothing is downloaded. The validation files are the real ones.
"""

import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    DistilBertModel,
    DistilBertTokenizerFast,
)

import hotel_router.distilbert as distilbert_module
from hotel_router.baseline import (
    COLUMNS,
    INPUT_FILES,
    TRAIN_FILE,
    load_validation,
    metrics,
    read_predictions,
)
from hotel_router.compare import vs_baseline
from hotel_router.distilbert import (
    evaluate,
    load_config,
    load_model,
    load_seeds,
    predict,
    run,
    seeded_name,
    train,
    training_health,
    with_seed,
    write_outputs,
)
from hotel_router.labels import INTENTS

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data/processed"
RESULTS = REPO / "results"
SCRIPT = REPO / "scripts/05_train_distilbert.py"
OUTPUTS = ("distilbert_metrics.json", "distilbert_predictions_val.csv")
TEST_FILES = ("bitext_test.csv", "synthetic_test.csv", "synthetic_test_probes.csv")
TRAIN_PER_INTENT = 40


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def only_inputs(tmp_path_factory) -> Path:
    """A processed folder holding the four input files (train cut down) and no test file."""
    d = tmp_path_factory.mktemp("processed")
    for name in INPUT_FILES:
        shutil.copy(PROCESSED / name, d / name)
    train = _read(PROCESSED / TRAIN_FILE).groupby("intent").head(TRAIN_PER_INTENT)
    train.to_csv(d / TRAIN_FILE, index=False)
    return d


@pytest.fixture(scope="module")
def tiny_model(only_inputs, tmp_path_factory) -> Path:
    """Encoder without a classification head, like distilbert-base-uncased."""
    d = tmp_path_factory.mktemp("tiny")
    texts = " ".join(_read(only_inputs / TRAIN_FILE)["text"]).lower()
    words = sorted(set(re.findall(r"[a-z0-9]+", texts)))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    (d / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    DistilBertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d)
    torch.manual_seed(0)
    config = DistilBertConfig(vocab_size=len(vocab), dim=32, hidden_dim=64, n_layers=2, n_heads=2)
    DistilBertModel(config).save_pretrained(d)
    return d


def _config(model: Path, **changes) -> dict:
    return {
        "model": str(model),
        "revision": None,
        "epochs": 2,
        "learning_rate": 0.003,
        "warmup_ratio": 0.1,
        "batch_size": 16,
        "max_length": 24,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "seed": 42,
        "class_weights": None,
        **changes,
    }


@pytest.fixture(scope="module")
def config_file(tiny_model, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("config") / "tiny.json"
    path.write_text(json.dumps(_config(tiny_model)), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def base(only_inputs, tmp_path_factory) -> Path:
    """The committed baseline, recorded as trained on as many rows as the cut-down train file."""
    rows = len(_read(only_inputs / TRAIN_FILE))
    return _baseline_dir(tmp_path_factory.mktemp("base"), "baseline", TRAIN_FILE, rows)


@pytest.fixture(scope="module")
def result(config_file, only_inputs, base):
    return run(load_config(config_file), only_inputs, base, device="cpu")


def _bitext_val_scores(model, tokenizer, processed: Path, config: dict) -> tuple[float, float]:
    val = _read(processed / "bitext_val.csv")
    return evaluate(model, tokenizer, val["text"], val["intent"], config, "cpu")


def test_never_opens_a_test_file(result, only_inputs):
    assert not any((only_inputs / name).exists() for name in TEST_FILES)
    assert len(result.predictions) > 0


_OPENED: list[str] | None = None  # the audit hook cannot be removed, so it is switched on and off


def _record_opens(event, args):
    if event == "open" and _OPENED is not None:
        _OPENED.append(str(args[0]))


sys.addaudithook(_record_opens)


def test_run_opens_no_test_file_even_when_test_files_sit_in_the_folder(
    config_file, only_inputs, tmp_path, base
):
    """Every file the run opens is recorded; decoy test files beside the inputs stay shut.

    Blind spots: the audit hook sees Python's `open` only, so a Rust or C reader or an mmap
    would not fire it; and only files in this tmp folder are checked, not a test file
    elsewhere on disk.
    """
    global _OPENED
    for name in INPUT_FILES:
        shutil.copy(only_inputs / name, tmp_path / name)
    for name in TEST_FILES:
        (tmp_path / name).write_text("text,intent\ndecoy,book_hotel\n", encoding="utf-8")
    _OPENED = []
    try:
        run(load_config(config_file), tmp_path, base, device="cpu")
        opened = list(_OPENED)
    finally:
        _OPENED = None
    in_folder = [Path(p).name for p in opened if Path(p).parent == tmp_path]
    assert set(INPUT_FILES) <= set(in_folder)  # the recorder sees reads of this folder
    assert not [name for name in in_folder if "test" in name]


def test_a_missing_input_file_stops_the_run(config_file, only_inputs, tmp_path, base):
    for name in INPUT_FILES[:-1]:
        shutil.copy(only_inputs / name, tmp_path / name)
    with pytest.raises(FileNotFoundError):
        run(load_config(config_file), tmp_path, base, device="cpu")


def test_settings_are_the_config_file_and_the_run_used_them(result, config_file):
    config = json.loads(config_file.read_text())
    assert result.metrics["settings"] == config
    assert result.metrics["device"] == "cpu"
    assert [e["epoch"] for e in result.metrics["per_epoch"]] == [1, 2]
    assert result.model.config.n_layers == 2 and result.model.config.dim == 32
    assert result.model.config.id2label == dict(enumerate(INTENTS))
    assert result.tokenizer.vocab_size == result.model.config.vocab_size


@pytest.mark.parametrize(
    ("change", "value"),
    [("learning_rate", 0.0), ("seed", 7), ("batch_size", 8), ("weight_decay", 0.5),
     ("warmup_ratio", 0.9), ("max_length", 6)],
)  # fmt: skip
def test_each_training_setting_changes_the_training(
    result, tiny_model, only_inputs, change, value, base
):
    other = run(_config(tiny_model, **{change: value}), only_inputs, base, device="cpu")
    assert other.metrics["per_epoch"] != result.metrics["per_epoch"]


def test_the_committed_config_loads_and_pins_the_revision():
    config = load_config(REPO / "configs/distilbert_b1.json")
    assert config["model"] == "distilbert-base-uncased"
    assert re.fullmatch(r"[0-9a-f]{40}", config["revision"])
    assert 3 <= config["epochs"] <= 5 and config["learning_rate"] == 2e-5


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        (lambda c: c.pop("warmup_ratio"), "warmup_ratio"),
        (lambda c: c.update(early_stopping=True), "early_stopping"),
        (lambda c: c.update(class_weights="balanced"), "class_weights"),
    ],
)
def test_a_config_the_run_cannot_follow_is_refused(tiny_model, tmp_path, damage, match):
    config = _config(tiny_model)
    damage(config)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_config(path)


def test_the_model_after_the_last_epoch_is_kept(tiny_model, only_inputs, tmp_path, base):
    """Bitext val gold is shuffled away from the text, so its loss gets worse as the
    model learns: any picking of the best epoch would keep an earlier model."""
    for name in INPUT_FILES:
        shutil.copy(only_inputs / name, tmp_path / name)
    val = _read(tmp_path / "bitext_val.csv")
    wrong = dict(zip(INTENTS, INTENTS[1:] + INTENTS[:1], strict=True))
    val["intent"] = val["intent"].map(wrong)
    val.to_csv(tmp_path / "bitext_val.csv", index=False)

    config = _config(tiny_model, epochs=3)
    kept = run(config, tmp_path, base, device="cpu")
    losses = [e["bitext_val_loss"] for e in kept.metrics["per_epoch"]]
    assert len(losses) == 3
    assert losses[-1] > min(losses)  # the check has something to catch
    loss, accuracy = _bitext_val_scores(kept.model, kept.tokenizer, tmp_path, config)
    assert round(loss, 6) == losses[-1]
    assert round(accuracy, 4) == kept.metrics["per_epoch"][-1]["bitext_val_accuracy"]


def test_the_tiny_model_learns(result):
    first, last = result.metrics["per_epoch"]
    assert last["bitext_val_loss"] < first["bitext_val_loss"] < math.log(len(INTENTS)) + 0.1
    assert last["bitext_val_accuracy"] > 3 / len(INTENTS)
    assert last["bitext_val_accuracy"] == result.metrics["bitext_val"]["accuracy"]


def test_the_saved_model_gives_identical_predictions(result, only_inputs, tmp_path):
    write_outputs(result, tmp_path / "out", tmp_path / "model")
    model, tokenizer = load_model(tmp_path / "model")
    again = predict(model, tokenizer, result.predictions, result.metrics["settings"], "cpu")
    pd.testing.assert_frame_equal(again, result.predictions[COLUMNS])
    assert isinstance(AutoTokenizer.from_pretrained(tmp_path / "model"), type(tokenizer))
    assert AutoModelForSequenceClassification.from_pretrained(
        tmp_path / "model"
    ).config.id2label == dict(enumerate(INTENTS))


def test_every_validation_row_appears_once(result):
    assert list(result.predictions.columns) == [*COLUMNS, "seed"]
    assert (result.predictions["seed"] == 42).all()
    counts = result.predictions["set"].value_counts().to_dict()
    assert counts == {"bitext_val": 1680, "synthetic_val": 280, "synthetic_val_probes": 18}
    assert not result.predictions.duplicated(["set", "text"]).any()
    synth = result.metrics["synthetic_val"]
    assert (synth["in_list_rows"], synth["off_list_rows"]) == (230, 50)
    assert result.predictions["confidence"].between(1 / len(INTENTS), 1).all()


def test_the_comparison_with_the_baseline_is_in_the_metrics_file(result):
    vs = result.metrics["vs_baseline"]
    assert vs["in_list_rows"] == 230
    assert vs["distilbert"]["macro_f1"] == result.metrics["synthetic_val"]["macro_f1"]
    saved = json.loads((RESULTS / "baseline_metrics.json").read_text())["synthetic_val"]
    assert vs["baseline"]["macro_f1"] == saved["macro_f1"]
    assert result.metrics["llm_gap"] is None


def test_the_optimizer_follows_the_standard_recipe(only_inputs, tiny_model, monkeypatch):
    """No weight decay on bias or LayerNorm values; gradients clipped every step."""
    groups, clips = [], []
    original_adamw, original_clip = torch.optim.AdamW, torch.nn.utils.clip_grad_norm_

    def spy_adamw(params, **kwargs):
        optimizer = original_adamw(params, **kwargs)
        groups.extend(optimizer.param_groups)
        return optimizer

    def spy_clip(params, max_norm, *args, **kwargs):
        clips.append(max_norm)
        return original_clip(params, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", spy_adamw)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)
    config = _config(tiny_model, epochs=1)
    rows = _read(only_inputs / "bitext_train.csv").head(2 * config["batch_size"])
    model, _, _ = train(config, rows, rows, "cpu")

    decayed = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    for name, param in model.named_parameters():
        is_bias_or_norm = name.endswith(".bias") or "norm" in name.lower()
        assert (id(param) in decayed) is not is_bias_or_norm, name
    assert clips == [config["max_grad_norm"]] * 2


def test_training_uses_exactly_the_bitext_train_rows(config_file, only_inputs, monkeypatch, base):
    seen = []
    original = distilbert_module.train

    def spy(settings, train_rows, *args, **kwargs):
        seen.append(train_rows.reset_index(drop=True))
        return original(settings, train_rows, *args, **kwargs)

    monkeypatch.setattr(distilbert_module, "train", spy)
    run(load_config(config_file), only_inputs, base, device="cpu")
    pd.testing.assert_frame_equal(seen[0], _read(only_inputs / TRAIN_FILE)[["text", "intent"]])


def test_batches_are_shuffled_with_a_generator_seeded_from_the_config(
    only_inputs, tiny_model, monkeypatch
):
    batches = []
    original = distilbert_module.DataLoader

    def spy(rows, **kwargs):
        collate = kwargs["collate_fn"]

        def record(batch):
            batches.append([text for text, _ in batch])
            return collate(batch)

        return original(rows, **{**kwargs, "collate_fn": record})

    monkeypatch.setattr(distilbert_module, "DataLoader", spy)
    config = _config(tiny_model, epochs=1, seed=7, batch_size=16)
    rows = _read(only_inputs / TRAIN_FILE).head(64)
    train(config, rows, rows, "cpu")
    reference = DataLoader(
        range(len(rows)),
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(7),
    )
    texts = rows["text"].tolist()
    assert batches[0] == [texts[i] for i in next(iter(reference)).tolist()]


def test_the_pinned_revision_reaches_from_pretrained(only_inputs, tiny_model, monkeypatch):
    calls = []
    for cls in (AutoTokenizer, AutoModelForSequenceClassification):
        original = cls.from_pretrained

        def spy(*args, _original=original, _name=cls.__name__, **kwargs):
            calls.append((_name, kwargs.get("revision")))
            return _original(*args, **{**kwargs, "revision": None})

        monkeypatch.setattr(cls, "from_pretrained", spy)
    config = _config(tiny_model, epochs=1, revision="abc123")
    rows = _read(only_inputs / TRAIN_FILE).head(16)
    train(config, rows, rows, "cpu")
    assert sorted(calls) == [
        ("AutoModelForSequenceClassification", "abc123"),
        ("AutoTokenizer", "abc123"),
    ]


def test_gradients_are_clipped_after_backward_and_before_the_step(
    only_inputs, tiny_model, monkeypatch
):
    events = []
    original_backward = torch.Tensor.backward
    original_clip = torch.nn.utils.clip_grad_norm_
    original_adamw = torch.optim.AdamW

    class SpyAdamW(original_adamw):
        def step(self, *args, **kwargs):
            events.append("step")
            return super().step(*args, **kwargs)

    def spy_backward(self, *args, **kwargs):
        events.append("backward")
        return original_backward(self, *args, **kwargs)

    def spy_clip(*args, **kwargs):
        events.append("clip")
        return original_clip(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", spy_backward)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)
    monkeypatch.setattr(torch.optim, "AdamW", SpyAdamW)
    rows = _read(only_inputs / TRAIN_FILE).head(32)
    train(_config(tiny_model, epochs=1, batch_size=16), rows, rows, "cpu")
    assert events == ["backward", "clip", "step"] * 2


def _epochs(losses, accuracy=0.99):
    return [
        {"epoch": n, "bitext_val_loss": loss, "bitext_val_accuracy": accuracy}
        for n, loss in enumerate(losses, 1)
    ]


@pytest.mark.parametrize(
    ("per_epoch", "healthy", "failed"),
    [
        (_epochs([0.055, 0.04, 0.03, 0.035]), True, []),
        (_epochs([0.05, 0.04, 0.03, 0.059]), True, []),  # late rise under 2x the lowest
        (_epochs([0.05, 0.03], accuracy=0.95), True, []),
        (_epochs([0.05, 0.03], accuracy=0.94), False, ["accuracy"]),
        (_epochs([0.3, 0.03, 0.06]), False, ["explosion"]),  # reaches 2x the lowest
        (_epochs([0.1, 0.03]), True, []),  # still improving: lowest means lowest so far
        (_epochs([0.03, 0.1]), False, ["explosion"]),
        (_epochs([0.03, 0.07, 0.03]), False, ["explosion"]),  # a spike that recovers still counts
        (_epochs([0.05, float("nan")]), False, ["nan"]),
        (_epochs([float("nan"), 0.05]), False, ["nan"]),
        (_epochs([0.0, 0.0]), True, []),  # a loss of exactly 0 is the lowest, not an explosion
        (_epochs([0.05, 0.0]), True, []),
        (_epochs([0.0, 0.01]), False, ["explosion"]),  # a rise from 0 still counts
    ],
)
def test_training_health(per_epoch, healthy, failed):
    health = training_health(per_epoch)
    assert health["healthy"] is healthy
    checks = {"nan": "no_nan", "explosion": "no_explosion", "accuracy": "accuracy_ok"}
    for name, key in checks.items():
        if name in failed:
            assert health[key] is False, key
        elif failed != ["nan"]:  # a NaN loss leaves nothing to compare the others with
            assert health[key] is True, key


def test_a_run_that_turns_nan_reaches_the_health_report(
    config_file, only_inputs, monkeypatch, base
):
    """Not a crash in the scoring: the metrics file says unhealthy (no_nan false)."""
    original = distilbert_module._logits

    def nan_logits(model, tokenizer, texts, settings, device):
        return original(model, tokenizer, texts, settings, device) * float("nan")

    monkeypatch.setattr(distilbert_module, "_logits", nan_logits)
    out = run(load_config(config_file), only_inputs, base, device="cpu")
    health = out.metrics["health"]
    assert health["healthy"] is False and health["no_nan"] is False


def test_a_nan_run_writes_nothing_and_exits_1(tiny_model, only_inputs, tmp_path, base):
    """Sentinel files in the output folders stay as they were; no new file appears."""
    config = tmp_path / "nan.json"
    config.write_text(json.dumps(_config(tiny_model, learning_rate=1e30)), encoding="utf-8")
    results, model = tmp_path / "results", tmp_path / "model"
    results.mkdir()
    model.mkdir()
    sentinels = {results / "distilbert_metrics.json": "keep metrics",
                 results / "distilbert_predictions_val.csv": "keep predictions",
                 model / "config.json": "keep model"}  # fmt: skip
    for path, text in sentinels.items():
        path.write_text(text, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, SCRIPT, "--config", config, "--processed-dir", only_inputs]
        + ["--out-dir", results, "--model-dir", model, "--device", "cpu"]
        + ["--baseline-dir", base],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1, done.stdout[-500:] + done.stderr[-500:]
    assert "TRAINING UNHEALTHY: failed no_nan" in done.stdout
    assert {p: p.read_text(encoding="utf-8") for p in sentinels} == sentinels
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == sorted(
        [*(p.name for p in sentinels), "nan.json"]
    )


def _script(config: Path, processed: Path, out: Path, base: Path) -> subprocess.CompletedProcess:
    args = ["--config", config, "--processed-dir", processed, "--out-dir", out / "results"]
    args += ["--baseline-dir", base]
    args += ["--model-dir", out / "model", "--device", "cpu"]
    return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)


@pytest.fixture(scope="module")
def script_runs(config_file, only_inputs, tmp_path_factory, base) -> list:
    outs = [tmp_path_factory.mktemp("script") for _ in range(2)]
    return [(out, _script(config_file, only_inputs, out, base)) for out in outs]


def test_two_cpu_runs_give_identical_files(script_runs, result):
    (a, _), (b, _) = script_runs
    for name in OUTPUTS:
        assert (a / "results" / name).read_bytes() == (b / "results" / name).read_bytes()
    # The script and a direct call run the same training and prediction.
    written = read_predictions(a / "results" / OUTPUTS[1])
    assert written["predicted"].tolist() == result.predictions["predicted"].tolist()
    assert written["confidence"].tolist() == result.predictions["confidence"].tolist()
    assert (a / "model" / "config.json").exists()


def test_metrics_can_be_recomputed_from_the_predictions_file(script_runs):
    out = script_runs[0][0] / "results"
    saved = json.loads((out / OUTPUTS[0]).read_text())
    recomputed = metrics(read_predictions(out / OUTPUTS[1]))
    assert {k: saved[k] for k in recomputed} == recomputed


def test_the_script_prints_the_numbers_and_exits_1_when_training_is_unhealthy(script_runs):
    """The tiny model cannot reach 95% on Bitext val, so this run is unhealthy."""
    out, done = script_runs[0]
    m = json.loads((out / "results" / OUTPUTS[0]).read_text())
    assert m["health"]["healthy"] is False
    assert done.returncode == 1, done.stderr
    vs, synth = m["vs_baseline"], m["synthetic_val"]
    for line in (
        "device: cpu",
        f"epoch 2/2: Bitext val loss {m['per_epoch'][1]['bitext_val_loss']:.6f}",
        f"synthetic_val: accuracy {synth['accuracy']}",
        f"macro-F1 {vs['distilbert']['macro_f1']}, 95% CI {vs['distilbert']['ci95']}",
        f"baseline macro-F1 {vs['baseline']['macro_f1']}, 95% CI {vs['baseline']['ci95']}",
        f"off-list AUROC: {synth['off_list_auroc']}",
        f"probes: {m['synthetic_val_probes']['right']} right",
        f"McNemar exact p = {vs['mcnemar']['p_value']:.3g}",
        "TRAINING UNHEALTHY",
    ):
        assert line in done.stdout, line
    table = [row.split() for row in done.stdout.splitlines()]
    for intent, recall in vs["recall_per_intent"].items():
        assert [intent, f"{recall['baseline']:.2f}", f"{recall['distilbert']:.2f}"] in table


def test_the_script_exits_0_when_training_is_healthy(tiny_model, only_inputs, tmp_path):
    """Bitext val repeats a few training messages, so one long epoch learns them."""
    for name in INPUT_FILES:
        shutil.copy(only_inputs / name, tmp_path / name)
    few = _read(only_inputs / TRAIN_FILE).groupby("intent").head(2)
    few.to_csv(tmp_path / "bitext_val.csv", index=False)
    pd.concat([few] * 150).to_csv(tmp_path / TRAIN_FILE, index=False)
    rows = len(few) * 150
    base = _baseline_dir(tmp_path / "base", "baseline", TRAIN_FILE, rows)
    config = tmp_path / "healthy.json"
    config.write_text(json.dumps(_config(tiny_model, epochs=1, learning_rate=0.005)))
    done = _script(config, tmp_path, tmp_path / "out", base)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "UNHEALTHY" not in done.stdout


# B2: the training file and the output names.


def _baseline_dir(folder: Path, name: str, train_file: str, train_rows: int = 0) -> Path:
    """The committed baseline predictions under another name, and a matching metrics file."""
    folder.mkdir(exist_ok=True)
    shutil.copy(RESULTS / "baseline_predictions_val.csv", folder / f"{name}_predictions_val.csv")
    text = json.dumps({"train_file": train_file, "train_rows": train_rows})
    (folder / f"{name}_metrics.json").write_text(text, encoding="utf-8")
    return folder


def _no_training(*args, **kwargs):
    raise AssertionError("training started")


@pytest.mark.parametrize(
    "name", ["synthetic_test.csv", "bitext_test.csv", "../processed/bitext_train.csv"]
)
def test_a_train_file_outside_the_list_is_refused_before_any_read(
    config_file, tmp_path, monkeypatch, name
):
    config = load_config(config_file)

    def no_read(*args, **kwargs):
        raise AssertionError("a file was read")

    monkeypatch.setattr(pd, "read_csv", no_read)
    monkeypatch.setattr(distilbert_module, "train", _no_training)
    with pytest.raises(ValueError, match="train file"):
        run(config, tmp_path, tmp_path, device="cpu", train_file=name)


@pytest.mark.parametrize(
    ("trained_on", "asked"),
    [
        ("bitext_train.csv", "bitext_varied_train.csv"),
        ("bitext_varied_train.csv", "bitext_train.csv"),
    ],
)
def test_a_baseline_trained_on_the_other_file_is_refused_before_training(
    config_file, only_inputs, tmp_path, monkeypatch, trained_on, asked
):
    for name in INPUT_FILES:
        shutil.copy(only_inputs / name, tmp_path / name)
    shutil.copy(tmp_path / TRAIN_FILE, tmp_path / "bitext_varied_train.csv")
    baseline_dir = _baseline_dir(tmp_path / "base", "baseline", trained_on)
    monkeypatch.setattr(distilbert_module, "train", _no_training)
    with pytest.raises(ValueError, match="same training data"):
        run(load_config(config_file), tmp_path, baseline_dir, device="cpu", train_file=asked)


@pytest.mark.parametrize("off_by", [-1, 1])
def test_a_baseline_with_other_training_rows_is_refused_before_training(
    config_file, only_inputs, tmp_path, monkeypatch, off_by
):
    rows = len(_read(only_inputs / TRAIN_FILE)) + off_by
    baseline_dir = _baseline_dir(tmp_path / "base", "baseline", TRAIN_FILE, rows)
    monkeypatch.setattr(distilbert_module, "train", _no_training)
    with pytest.raises(ValueError, match="same training data"):
        run(load_config(config_file), only_inputs, baseline_dir, device="cpu")


@pytest.mark.parametrize("missing", ["baseline_metrics.json", "baseline_predictions_val.csv"])
def test_a_missing_baseline_file_stops_the_run_before_training(
    config_file, only_inputs, tmp_path, monkeypatch, missing
):
    baseline_dir = _baseline_dir(tmp_path / "base", "baseline", TRAIN_FILE)
    (baseline_dir / missing).unlink()
    monkeypatch.setattr(distilbert_module, "train", _no_training)
    with pytest.raises(FileNotFoundError, match=missing):
        run(load_config(config_file), only_inputs, baseline_dir, device="cpu")


@pytest.fixture(scope="module")
def combined(only_inputs, tmp_path_factory) -> tuple[Path, Path, int]:
    """A processed folder with only the combined train file, and a baseline trained on it."""
    d = tmp_path_factory.mktemp("combined")
    for name in INPUT_FILES:
        if name != TRAIN_FILE:
            shutil.copy(only_inputs / name, d / name)
    train_rows = _read(only_inputs / TRAIN_FILE)
    both = pd.concat([train_rows, train_rows.head(3)])
    both.to_csv(d / "bitext_varied_train.csv", index=False)
    rows = len(train_rows) + 3
    base = _baseline_dir(d / "base", "baseline_varied", "bitext_varied_train.csv", rows)
    return d, base, len(train_rows) + 3


def test_a_run_on_the_combined_file_records_what_it_used(config_file, combined):
    processed, baseline_dir, rows = combined
    out = run(
        load_config(config_file),
        processed,
        baseline_dir,
        device="cpu",
        train_file="bitext_varied_train.csv",
        baseline_name="baseline_varied",
    )
    assert list(out.metrics)[:4] == ["settings", "train_file", "train_rows", "baseline_name"]
    assert out.metrics["train_file"] == "bitext_varied_train.csv"
    assert out.metrics["train_rows"] == rows
    assert out.metrics["baseline_name"] == "baseline_varied"


def test_a_custom_name_writes_only_files_with_that_name(result, tmp_path):
    paths = write_outputs(result, tmp_path / "out", tmp_path / "model", name="distilbert_varied")
    expected = ["distilbert_varied_metrics.json", "distilbert_varied_predictions_val.csv"]
    assert [p.name for p in paths[:2]] == expected
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == expected


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--train-file", "bitext_varied_train.csv"], "overwrite"),
        (["--train-file", "bitext_varied_train.csv", "--name", "distilbert"], "overwrite"),
        (["--name", "../distilbert"], "[a-z0-9_]+"),
        (["--name", "baseline"], "--name"),
        (["--name", "baseline_x"], "--name"),
        (["--name", "distilbert_varied"], "--name"),
    ],
)
def test_the_script_guard_exits_2_and_writes_nothing(
    config_file, only_inputs, tmp_path, extra, message
):
    args = [sys.executable, SCRIPT, "--config", config_file, "--processed-dir", only_inputs]
    args += ["--out-dir", tmp_path / "results", "--model-dir", tmp_path / "model"]
    done = subprocess.run(args + ["--device", "cpu", *extra], capture_output=True, text=True)
    assert done.returncode == 2, done.stdout + done.stderr
    assert message in done.stderr
    assert not list(tmp_path.iterdir())


def test_the_script_passes_the_new_flags_through_and_names_the_model_folder(
    config_file, combined, tmp_path, monkeypatch
):
    """ROOT points at tmp_path, so the default --model-dir can be used without touching models/."""
    processed, baseline_dir, rows = combined
    spec = importlib.util.spec_from_file_location("train_distilbert_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    argv = ["05", "--config", config_file, "--processed-dir", processed]
    argv += ["--baseline-dir", baseline_dir, "--baseline-name", "baseline_varied"]
    argv += ["--train-file", "bitext_varied_train.csv", "--name", "distilbert_varied"]
    monkeypatch.setattr(sys, "argv", [str(a) for a in [*argv, "--device", "cpu"]])
    script.main()
    saved = json.loads((tmp_path / "results/distilbert_varied_metrics.json").read_text())
    assert (saved["train_rows"], saved["baseline_name"]) == (rows, "baseline_varied")
    assert (tmp_path / "models/distilbert_varied_seed42/config.json").exists()
    assert len(list((tmp_path / "results").iterdir())) == 2


# The committed seed-42 run. CI cannot retrain it, so these check the committed files.


def _committed() -> tuple[dict, pd.DataFrame]:
    saved = json.loads((RESULTS / "distilbert_metrics.json").read_text())
    return saved, read_predictions(RESULTS / "distilbert_predictions_val.csv")


def test_committed_metrics_recompute_from_the_committed_predictions():
    saved, predictions = _committed()
    for key, value in metrics(predictions).items():
        assert saved[key] == value, key
    baseline = read_predictions(RESULTS / "baseline_predictions_val.csv")
    assert saved["vs_baseline"] == vs_baseline(predictions, baseline)


def test_committed_run_used_the_committed_config_and_was_healthy():
    saved, predictions = _committed()
    config = load_config(REPO / "configs/distilbert_b1.json")
    assert saved["settings"] == config
    assert [e["epoch"] for e in saved["per_epoch"]] == list(range(1, config["epochs"] + 1))
    assert saved["health"] == training_health(saved["per_epoch"])
    assert saved["health"]["healthy"]
    assert set(predictions["seed"].astype(int)) == {config["seed"]}


def test_committed_predictions_cover_every_validation_row_once():
    _, predictions = _committed()
    files = json.loads((REPO / "results/data_report.json").read_text())["synthetic"]["files"]
    assert predictions["set"].value_counts().to_dict() == {
        "bitext_val": 1680,
        "synthetic_val": files["synthetic_val"]["rows"],
        "synthetic_val_probes": files["synthetic_val_probes"]["rows"],
    }
    val = load_validation(PROCESSED)
    for column in ("set", "text", "gold", "shortcut"):
        assert predictions[column].tolist() == val[column].tolist(), column


# X1: extra seeds.

SEEDS_FILE = REPO / "configs/x1_seeds.json"


def test_load_seeds_accepts_the_committed_file():
    seeds = load_seeds(SEEDS_FILE)
    assert seeds["seeds"] == [42, 43, 44, 45, 46]
    assert seeds["declared_seed"] == 42
    assert seeds["m4_row"] == "bitext_varied_train.csv"


@pytest.mark.parametrize(
    "damage",
    [
        {"seeds": [42, 43]},
        {"seeds": [42, 43, 44, 45, 46, 47]},
        {"seeds": [42, 43, 43]},
        {"declared_seed": 7},
        {"m4_row": "bitext_test.csv"},
    ],
    ids=["two", "six", "repeated", "declared-missing", "unknown-m4-row"],
)
def test_load_seeds_refuses_bad_files(tmp_path, damage):
    bad = tmp_path / "seeds.json"
    bad.write_text(json.dumps({**json.loads(SEEDS_FILE.read_text()), **damage}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_seeds(bad)


def test_with_seed_copies():
    config = load_config(REPO / "configs/distilbert_b1.json")
    seeded = with_seed(config, 43)
    assert seeded["seed"] == 43
    assert {k: v for k, v in seeded.items() if k != "seed"} == {
        k: v for k, v in config.items() if k != "seed"
    }
    assert config["seed"] == 42
    assert seeded_name("distilbert_varied", 43) == "distilbert_varied_seed43"


def _script_module():
    spec = importlib.util.spec_from_file_location("train_distilbert_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.parametrize("seed", ["7", "42"])
def test_script_refuses_undeclared_or_config_seed(seed, monkeypatch, capsys):
    script = _script_module()

    def fail(*args, **kwargs):
        raise AssertionError("run must not be called")

    monkeypatch.setattr(script, "run", fail)
    monkeypatch.setattr(sys, "argv", ["05", "--seed", seed])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 2
    assert "--seed" in capsys.readouterr().err


def _healthy_run_stub():
    from types import SimpleNamespace

    score = {"accuracy": 0.9, "macro_f1": 0.9, "off_list_auroc": 0.9}
    ci = {"macro_f1": 0.9, "ci95": [0.8, 1.0]}
    metrics_stub = {
        "health": {"no_nan": True, "healthy": True},
        "bitext_val": score,
        "synthetic_val": score,
        "synthetic_val_probes": {"right": 1, "wrong": 0, "rows": 1},
        "vs_baseline": {
            "distilbert": ci,
            "baseline": ci,
            "mcnemar": {"p_value": 1.0, "only_distilbert_right": 0, "only_baseline_right": 0},
            "recall_per_intent": {},
        },
    }
    return SimpleNamespace(metrics=metrics_stub)


def test_script_seeded_outputs(monkeypatch, tmp_path):
    script = _script_module()
    monkeypatch.setattr(script, "ROOT", tmp_path)
    calls = {}

    def fake_run(config, *args, **kwargs):
        calls["config"] = config
        return _healthy_run_stub()

    def fake_write(result, out_dir, model_dir, name):
        calls["write"] = (Path(model_dir), name)
        return ()

    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "write_outputs", fake_write)
    argv = ["05", "--config", str(REPO / "configs/distilbert_b1.json")]
    argv += ["--seeds-file", str(SEEDS_FILE), "--seed", "43"]
    argv += ["--name", "distilbert_varied", "--train-file", "bitext_varied_train.csv"]
    monkeypatch.setattr(sys, "argv", argv)
    assert script.main() == 0
    assert calls["config"]["seed"] == 43
    assert calls["write"] == (
        tmp_path / "models/distilbert_varied_seed43",
        "distilbert_varied_seed43",
    )
