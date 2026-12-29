"""Load the DistilBERT router as PyTorch or ONNX and run it on texts (M5 B1).

Both runners return the predicted class index per text (argmax of the logits), so the
ONNX export can be checked against the PyTorch model prediction by prediction.
Inference is deterministic: no sampling, no dropout (the model is put in eval mode).
"""

from pathlib import Path

import numpy as np
import onnxruntime
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 64  # same as configs/distilbert_b1.json
BATCH_SIZE = 32
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "distilbert_varied_seed42"


def load_pytorch_model(checkpoint_dir: str, device: str = "cpu") -> torch.nn.Module:
    """Load the checkpoint in eval mode; the tokenizer rides along as `model.tokenizer`."""
    path = Path(checkpoint_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    model = AutoModelForSequenceClassification.from_pretrained(str(path))
    model.tokenizer = AutoTokenizer.from_pretrained(str(path))
    return model.to(device).eval()


def load_onnx_model(onnx_path: str, num_threads: int | None = None) -> onnxruntime.InferenceSession:
    """Open an ONNX file on CPU; the tokenizer rides along as `session.tokenizer`.

    The tokenizer comes from the ONNX file's folder if it holds one, otherwise from the
    M4 checkpoint (the export does not change the vocabulary). `num_threads` caps both
    ONNX Runtime thread pools (None keeps the default).
    """
    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
    options = None
    if num_threads is not None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = num_threads
    session = onnxruntime.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    source = path.parent if (path.parent / "tokenizer.json").exists() else DEFAULT_CHECKPOINT
    session.tokenizer = AutoTokenizer.from_pretrained(str(source))
    return session


def _batches(texts: list[str]):
    for start in range(0, len(texts), BATCH_SIZE):
        yield texts[start : start + BATCH_SIZE]


def _check_width(logits: np.ndarray, intent_labels: list[str]) -> None:
    if intent_labels and logits.shape[-1] != len(intent_labels):
        raise ValueError(f"Model has {logits.shape[-1]} outputs, got {len(intent_labels)} labels")


def run_pytorch_inference(model, texts: list[str], intent_labels: list[str]) -> np.ndarray:
    """Predicted class index for each text, shape (len(texts),)."""
    preds: list[np.ndarray] = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch in _batches(list(texts)):
            enc = model.tokenizer(
                batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
            ).to(device)
            logits = model(**enc).logits.cpu().numpy()
            _check_width(logits, intent_labels)
            preds.append(logits.argmax(axis=-1))
    return np.concatenate(preds) if preds else np.array([], dtype=np.int64)


def run_onnx_inference(session, texts: list[str], intent_labels: list[str]) -> np.ndarray:
    """Predicted class index for each text, shape (len(texts),)."""
    wanted = {i.name for i in session.get_inputs()}
    preds: list[np.ndarray] = []
    for batch in _batches(list(texts)):
        enc = session.tokenizer(
            batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="np"
        )
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in wanted}
        logits = session.run(None, feeds)[0]
        _check_width(logits, intent_labels)
        preds.append(logits.argmax(axis=-1))
    return np.concatenate(preds) if preds else np.array([], dtype=np.int64)


def accuracy_match(pytorch_preds: np.ndarray, onnx_preds: np.ndarray) -> tuple[int, int]:
    """(number of equal predictions, total). Raises if the two arrays differ in length."""
    if pytorch_preds.shape != onnx_preds.shape:
        raise ValueError(f"Shapes differ: {pytorch_preds.shape} vs {onnx_preds.shape}")
    return int((pytorch_preds == onnx_preds).sum()), int(pytorch_preds.size)
