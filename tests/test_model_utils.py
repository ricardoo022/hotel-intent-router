"""Tests for the shared PyTorch / ONNX loading and inference helpers (M5 B1)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hotel_router.labels import INTENTS
from hotel_router.model_utils import (
    accuracy_match,
    load_onnx_model,
    load_pytorch_model,
    run_onnx_inference,
    run_pytorch_inference,
)

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "models" / "distilbert_varied_seed42"

needs_checkpoint = pytest.mark.skipif(not CHECKPOINT.exists(), reason="M4 checkpoint not present")


@pytest.fixture(scope="module")
def texts() -> list[str]:
    val = pd.read_csv(ROOT / "data" / "processed" / "synthetic_val.csv")
    return val["text"].head(5).tolist()


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory) -> str:
    """A throwaway ONNX export of the checkpoint (the real export is M5 Task 2)."""
    model = load_pytorch_model(str(CHECKPOINT))
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    ids = torch.ones((1, 8), dtype=torch.long)
    torch.onnx.export(
        model,
        (ids, torch.ones_like(ids)),
        str(path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        dynamo=False,
    )
    return str(path)


@needs_checkpoint
def test_load_pytorch_model_exists():
    model = load_pytorch_model(str(CHECKPOINT))
    assert model.config.num_labels == 23


def test_load_pytorch_model_missing_file():
    with pytest.raises(FileNotFoundError):
        load_pytorch_model("models/does_not_exist")


def test_load_onnx_model_missing_file():
    with pytest.raises(FileNotFoundError):
        load_onnx_model("models/does_not_exist.onnx")


@needs_checkpoint
def test_load_onnx_model_session(onnx_path):
    session = load_onnx_model(onnx_path)
    assert len(session.get_inputs()) >= 1
    assert len(session.get_outputs()) >= 1


@needs_checkpoint
def test_pytorch_inference_shape(texts):
    preds = run_pytorch_inference(load_pytorch_model(str(CHECKPOINT)), texts, list(INTENTS))
    assert preds.shape == (5,)
    assert preds.min() >= 0 and preds.max() <= 22


@needs_checkpoint
def test_onnx_inference_shape(texts, onnx_path):
    preds = run_onnx_inference(load_onnx_model(onnx_path), texts, list(INTENTS))
    assert preds.shape == (5,)
    assert preds.min() >= 0 and preds.max() <= 22


@needs_checkpoint
def test_empty_texts_give_empty_array(onnx_path):
    model = load_pytorch_model(str(CHECKPOINT))
    assert run_pytorch_inference(model, [], list(INTENTS)).shape == (0,)
    assert run_onnx_inference(load_onnx_model(onnx_path), [], list(INTENTS)).shape == (0,)


def test_accuracy_match_identical():
    preds = np.arange(280) % 23
    assert accuracy_match(preds, preds.copy()) == (280, 280)


def test_accuracy_match_partial():
    assert accuracy_match(np.array([0, 1, 2, 0, 1]), np.array([0, 1, 0, 0, 1])) == (4, 5)


def test_accuracy_match_zero():
    assert accuracy_match(np.array([0, 1, 2, 3, 4]), np.array([1, 2, 3, 4, 5])) == (0, 5)


def test_accuracy_match_length_mismatch():
    with pytest.raises(ValueError):
        accuracy_match(np.array([0, 1]), np.array([0]))
