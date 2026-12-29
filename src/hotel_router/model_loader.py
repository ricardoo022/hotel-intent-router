"""Load the ONNX router and predict an intent with a temperature-scaled confidence."""

import json
import time
from pathlib import Path

import numpy as np

from hotel_router.model_utils import DEFAULT_CHECKPOINT, MAX_LENGTH, load_onnx_model
from hotel_router.validation import validate_message


def load_intents(checkpoint_dir: Path = DEFAULT_CHECKPOINT) -> list[str]:
    """The 23 intent names, in model output order (`id2label` of the checkpoint config)."""
    id2label = json.loads((checkpoint_dir / "config.json").read_text())["id2label"]
    return [id2label[str(i)] for i in range(len(id2label))]


class ModelInference:
    def __init__(self, model_path: str, temperature: float):
        self.session = load_onnx_model(model_path)
        self.temperature = float(temperature)
        self.intents = load_intents()
        self._inputs = {i.name for i in self.session.get_inputs()}

    def _infer(self, text: str) -> tuple[str, float]:
        enc = self.session.tokenizer(
            [text], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="np"
        )
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self._inputs}
        logits = self.session.run(None, feeds)[0][0].astype(np.float64) / self.temperature
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        best = int(probs.argmax())
        return self.intents[best], float(probs[best])

    def predict(self, text: str) -> tuple[str, float]:
        """Return (intent, softmax(logits / T) confidence of that intent)."""
        validate_message(text)
        return self._infer(text)

    def predict_timed(self, text: str) -> tuple[str, float, float]:
        """Like `predict`, plus latency in ms from tokenization start to softmax output."""
        validate_message(text)
        start = time.perf_counter()
        intent, confidence = self._infer(text)
        return intent, confidence, (time.perf_counter() - start) * 1000.0
