"""M3: DistilBERT fine-tuned on one training file with one fixed schedule, no search.

A plain PyTorch loop. The schedule comes from a config file written before the run, and
the model after the last epoch is kept: nothing picks an epoch. Bitext val is scored
after each epoch only to show that training did not diverge. Scored like the baseline,
and it reads only a training file in baseline.TRAIN_FILES, the validation files and the
baseline's two output files, so it cannot touch a test file.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
    set_seed,
)

from hotel_router.baseline import (
    COLUMNS,
    DIGITS,
    TRAIN_FILE,
    TRAIN_FILES,
    check_train_file,
    load_validation,
    metrics,
    read_predictions,
)
from hotel_router.compare import vs_baseline
from hotel_router.labels import INTENTS

SETTING_NAMES = (
    "model",
    "revision",
    "epochs",
    "learning_rate",
    "warmup_ratio",
    "batch_size",
    "max_length",
    "weight_decay",
    "max_grad_norm",
    "seed",
    "class_weights",
)
MIN_BITEXT_VAL_ACCURACY = 0.95
MAX_LOSS_RISE = 2  # a loss this many times the lowest seen so far is an explosion
DEFAULT_NAME = "distilbert"
METRICS_FILE = f"{DEFAULT_NAME}_metrics.json"
PREDICTIONS_FILE = f"{DEFAULT_NAME}_predictions_val.csv"
_LABEL_ID = {intent: n for n, intent in enumerate(INTENTS)}  # label id = position in INTENTS


@dataclass(frozen=True)
class DistilBertRun:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    predictions: pd.DataFrame
    metrics: dict


def load_config(path: str | Path) -> dict:
    """The schedule, as written. Refuses anything the run would not follow."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = sorted(set(SETTING_NAMES) - set(config))
    unknown = sorted(set(config) - set(SETTING_NAMES))
    if missing or unknown:
        raise ValueError(f"{path}: missing settings {missing}, unknown settings {unknown}")
    if config["class_weights"] is not None:
        raise ValueError(f"{path}: class_weights must be null: weighted training is not built")
    return config


def load_seeds(path: str | Path) -> dict:
    """The X1 seed list (configs/x1_seeds.json). Refuses a list the item did not declare."""
    seeds = json.loads(Path(path).read_text(encoding="utf-8"))
    listed = seeds.get("seeds")
    if (
        not isinstance(listed, list)
        or not 3 <= len(listed) <= 5
        or not all(isinstance(n, int) and not isinstance(n, bool) for n in listed)
        or len(set(listed)) != len(listed)
    ):
        raise ValueError(f"{path}: seeds must be 3 to 5 unique ints, got {listed!r}")
    if seeds.get("declared_seed") not in listed:
        raise ValueError(f"{path}: declared_seed {seeds.get('declared_seed')!r} is not in seeds")
    if seeds.get("m4_row") not in TRAIN_FILES:
        raise ValueError(f"{path}: m4_row {seeds.get('m4_row')!r} is not in {TRAIN_FILES}")
    return seeds


def with_seed(config: dict, seed: int) -> dict:
    """A copy of the config with another seed; the input is not changed."""
    return {**config, "seed": seed}


def seeded_name(name: str, seed: int) -> str:
    return f"{name}_seed{seed}"


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _read_bitext(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["text", "intent"], dtype=str, keep_default_na=False)


def _encode(tokenizer, texts: list[str], max_length: int, device: str) -> dict:
    batch = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    return {"input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device)}  # fmt: skip


def _logits(model, tokenizer, texts: list[str], settings: dict, device: str) -> torch.Tensor:
    """Logits for every text, in order, with dropout off. Returned on the CPU."""
    model.eval()
    size = settings["batch_size"]
    with torch.no_grad():
        parts = [
            model(**_encode(tokenizer, texts[i : i + size], settings["max_length"], device)).logits
            for i in range(0, len(texts), size)
        ]
    return torch.cat(parts).float().cpu()


def evaluate(model, tokenizer, texts, intents, settings: dict, device: str) -> tuple[float, float]:
    """Mean cross-entropy and accuracy on labelled messages."""
    logits = _logits(model, tokenizer, list(texts), settings, device)
    gold = torch.tensor([_LABEL_ID[i] for i in intents])
    loss = torch.nn.functional.cross_entropy(logits, gold).item()
    return loss, (logits.argmax(dim=1) == gold).float().mean().item()


def _param_groups(model, weight_decay: float) -> list[dict]:
    """As in the Hugging Face Trainer: biases and LayerNorm values (the 1-D ones) never decay."""
    params = [p for p in model.parameters() if p.requires_grad]
    return [
        {"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]


def train(
    settings: dict,
    train_rows: pd.DataFrame,
    val_rows: pd.DataFrame,
    device: str,
    log: Callable[[str], None] | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, list[dict]]:
    """Fine-tune for exactly settings["epochs"] epochs; return the model as it ends."""
    set_seed(settings["seed"])  # before loading: the new classification head starts random
    source = {"pretrained_model_name_or_path": settings["model"], "revision": settings["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(**source)
    model = AutoModelForSequenceClassification.from_pretrained(
        **source,
        num_labels=len(INTENTS),
        id2label=dict(enumerate(INTENTS)),
        label2id=_LABEL_ID,
    ).to(device)

    rows = list(zip(train_rows["text"], (_LABEL_ID[i] for i in train_rows["intent"]), strict=True))
    loader = DataLoader(
        rows,
        batch_size=settings["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(settings["seed"]),
        collate_fn=lambda batch: ([t for t, _ in batch], [y for _, y in batch]),
    )
    steps = len(loader) * settings["epochs"]
    optimizer = torch.optim.AdamW(
        _param_groups(model, settings["weight_decay"]), lr=settings["learning_rate"]
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(settings["warmup_ratio"] * steps), steps
    )

    per_epoch = []
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        for texts, labels in loader:
            batch = _encode(tokenizer, texts, settings["max_length"], device)
            model(**batch, labels=torch.tensor(labels, device=device)).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        loss, accuracy = evaluate(
            model, tokenizer, val_rows["text"], val_rows["intent"], settings, device
        )
        per_epoch.append(
            {
                "epoch": epoch,
                "bitext_val_loss": round(loss, DIGITS),
                "bitext_val_accuracy": round(accuracy, 4),
            }
        )
        if log:
            log(
                f"epoch {epoch}/{settings['epochs']}: "
                f"Bitext val loss {loss:.6f}, accuracy {accuracy:.4f}"
            )
    return model, tokenizer, per_epoch


def predict(model, tokenizer, val: pd.DataFrame, settings: dict, device: str) -> pd.DataFrame:
    """The baseline's columns: top intent and its softmax probability."""
    logits = _logits(model, tokenizer, val["text"].tolist(), settings, device)
    confidence, top = logits.double().softmax(dim=1).max(dim=1)
    out = val.copy()
    out["predicted"] = [INTENTS[i] for i in top.tolist()]
    out["confidence"] = confidence.numpy().round(DIGITS)
    return out[COLUMNS]


def training_health(per_epoch: list[dict]) -> dict:
    """Plan M3 B1: no NaN, no explosion, Bitext val accuracy >= 95% at the end."""
    losses = [e["bitext_val_loss"] for e in per_epoch]
    accuracies = [e["bitext_val_accuracy"] for e in per_epoch]
    no_nan = not any(math.isnan(x) for x in (*losses, *accuracies))
    checks = {
        "no_nan": no_nan,
        "no_explosion": no_nan
        and all(
            x <= min(losses[: n + 1]) or x < MAX_LOSS_RISE * min(losses[: n + 1])
            for n, x in enumerate(losses)
        ),  # the lowest loss so far is never an explosion, even when it is exactly 0
        "accuracy_ok": accuracies[-1] >= MIN_BITEXT_VAL_ACCURACY,
    }
    return {"healthy": all(checks.values()), **checks}


def run(
    config: dict,
    processed_dir: str | Path,
    baseline_dir: str | Path,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
    train_file: str = TRAIN_FILE,
    baseline_name: str = "baseline",
) -> DistilBertRun:
    """Train one model on the training file, score it on the validation sets."""
    check_train_file(train_file)
    processed_dir, baseline_dir = Path(processed_dir), Path(baseline_dir)
    device = device or pick_device()
    train_rows = _read_bitext(processed_dir / train_file)
    val = load_validation(processed_dir)
    bitext_val = _read_bitext(processed_dir / "bitext_val.csv")
    baseline = read_predictions(baseline_dir / f"{baseline_name}_predictions_val.csv")
    baseline_metrics = baseline_dir / f"{baseline_name}_metrics.json"
    recorded = json.loads(baseline_metrics.read_text(encoding="utf-8"))
    trained_on = recorded.get("train_file"), recorded.get("train_rows")
    if trained_on != (train_file, len(train_rows)):
        raise ValueError(
            f"{baseline_metrics}: the baseline was trained on {trained_on[0]!r} "
            f"({trained_on[1]} rows), this run on {train_file!r} ({len(train_rows)} rows): "
            "models are only compared within the same training data"
        )

    if log:
        log(f"device: {device}")
    model, tokenizer, per_epoch = train(config, train_rows, bitext_val, device, log)
    predictions = predict(model, tokenizer, val, config, device).assign(seed=config["seed"])
    health = training_health(per_epoch)
    result = {
        "settings": config,
        "train_file": train_file,
        "train_rows": len(train_rows),
        "baseline_name": baseline_name,
        "device": device,
        "per_epoch": per_epoch,
        "health": health,
    }
    if health["no_nan"]:  # NaN confidences cannot be scored: the health report says why
        result |= {
            **metrics(predictions),
            "vs_baseline": vs_baseline(predictions, baseline),
            "llm_gap": None,  # E1 (the LLM's score on the same messages) is not in yet
        }
    return DistilBertRun(model, tokenizer, predictions, result)


def write_outputs(
    result: DistilBertRun, out_dir: str | Path, model_dir: str | Path, name: str = DEFAULT_NAME
) -> tuple[Path, Path, Path]:
    out_dir, model_dir = Path(out_dir), Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"{name}_metrics.json"
    predictions_path = out_dir / f"{name}_predictions_val.csv"
    text = json.dumps(result.metrics, indent=2, ensure_ascii=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8")
    result.predictions.to_csv(predictions_path, index=False, float_format=f"%.{DIGITS}f")
    result.model.save_pretrained(model_dir)
    result.tokenizer.save_pretrained(model_dir)
    return metrics_path, predictions_path, model_dir


def load_model(model_dir: str | Path, device: str = "cpu"):
    """A saved run's model and tokenizer, ready to predict."""
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    return model, AutoTokenizer.from_pretrained(model_dir)
