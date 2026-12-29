"""Export the DistilBERT router to ONNX and check it predicts like the PyTorch model (M5 B1)."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hotel_router.model_utils import (
    DEFAULT_CHECKPOINT,
    MAX_LENGTH,
    accuracy_match,
    load_onnx_model,
    run_onnx_inference,
    run_pytorch_inference,
)

ONNX_FILENAME = "distilbert_varied_seed42.onnx"
OPSET_VERSION = 14


def check_source_model(checkpoint_dir: str, expected_sha256: str) -> str:
    """SHA-256 of `model.safetensors`; raise ValueError naming both hashes if it differs."""
    digest = hashlib.sha256()
    with open(Path(checkpoint_dir) / "model.safetensors", "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Source model hash {actual} does not match expected {expected_sha256}")
    return actual


class _LogitsOnly(torch.nn.Module):
    """Wrap the model so the traced graph returns the logits tensor, not a ModelOutput."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_model_to_onnx(
    pytorch_model, checkpoint_dir: str, output_path: str, sample_texts: list[str]
) -> dict:
    """Write `<output_path>/distilbert_varied_seed42.onnx`; return path, size, checkpoint hash.

    `output_path` is a folder (created if missing). The tokenizer is saved next to the
    ONNX file so `load_onnx_model` finds it there.
    """
    config = Path(checkpoint_dir) / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"Checkpoint config not found: {config}")
    checkpoint_hash = hashlib.sha256(config.read_bytes()).hexdigest()

    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / ONNX_FILENAME

    device = next(pytorch_model.parameters()).device
    enc = pytorch_model.tokenizer(
        list(sample_texts[:1]) or ["hello"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(device)

    # The wrapper must be in eval mode itself: torch.onnx.export restores the wrapper's
    # training flag afterwards, which would switch dropout back on in the wrapped model.
    pytorch_model.eval()
    wrapper = _LogitsOnly(pytorch_model).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (enc["input_ids"], enc["attention_mask"]),
            str(onnx_path),
            opset_version=OPSET_VERSION,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch"},
            },
            dynamo=False,
        )
    pytorch_model.eval()
    pytorch_model.tokenizer.save_pretrained(str(out_dir))

    return {
        "onnx_path": str(onnx_path),
        "model_size_mb": float(os.path.getsize(onnx_path) / 1e6),
        "checkpoint_hash": checkpoint_hash,
    }


def validate_onnx_matches_pytorch(
    pytorch_model, onnx_path: str, val_texts: list[str], val_intents: list[str]
) -> dict:
    """Run both models on every text; raise AssertionError unless all predictions agree."""
    session = load_onnx_model(onnx_path)
    # val_intents is one label per row, not the label list, so the width check is skipped.
    pt_preds = run_pytorch_inference(pytorch_model, val_texts, [])
    onnx_preds = run_onnx_inference(session, val_texts, [])
    matches, total = accuracy_match(pt_preds, onnx_preds)
    if matches != total:
        raise AssertionError(f"{matches} of {total} matched")
    return {"matches": matches, "total": total, "all_match": matches == total}


def compare_scaled_confidence(
    onnx_session, texts: list[str], reference_csv: str, temperature: float
) -> dict:
    """Compare ONNX intent and softmax(logits / T) confidence with the M4 scaled predictions.

    Reference rows are the `synthetic_val` rows of `reference_csv`, looked up by text.
    """
    ref = pd.read_csv(reference_csv, keep_default_na=False)
    ref = ref[ref["set"] == "synthetic_val"].set_index("text")
    if not ref.index.is_unique:
        raise ValueError(f"Reference texts in {reference_csv} are not unique")
    id2label = {
        int(k): v
        for k, v in json.loads((DEFAULT_CHECKPOINT / "config.json").read_text())["id2label"].items()
    }
    wanted = {i.name for i in onnx_session.get_inputs()}
    same_intent, max_diff, over = 0, 0.0, 0
    for text in texts:
        enc = onnx_session.tokenizer(
            [text], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="np"
        )
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in wanted}
        logits = onnx_session.run(None, feeds)[0][0].astype(np.float64) / temperature
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        row = ref.loc[text]
        same_intent += int(id2label[int(probs.argmax())] == row["predicted"])
        diff = abs(float(probs.max()) - float(row["confidence"]))
        max_diff = max(max_diff, diff)
        over += int(diff > 0.001)
    return {
        "rows": len(texts),
        "same_intent": same_intent,
        "max_confidence_diff": max_diff,
        "rows_over_0_001": over,
    }
