"""M4 B1: temperature scaling (Guo et al. 2017) for the declared model's confidence."""

import math

import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(logits: torch.Tensor, gold: torch.Tensor) -> dict:
    """Fit one temperature T on log T with L-BFGS, minimising the NLL of the gold intents."""
    if logits.shape[0] == 0 or logits.ndim != 2 or gold.shape != (logits.shape[0],):
        raise ValueError(f"need logits (n, k) and gold (n,) with n > 0; got {tuple(logits.shape)}")
    logits = logits.to(torch.float64)
    gold = gold.to(torch.int64)
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    steps: list[float] = []

    def nll_at(value: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits / torch.exp(value), gold)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = nll_at(log_t)
        loss.backward()
        steps.append(loss.item())
        return loss

    optimizer = torch.optim.LBFGS(
        [log_t],
        max_iter=100,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
    )
    with torch.no_grad():
        nll_before = nll_at(log_t).item()
    optimizer.step(closure)
    with torch.no_grad():
        nll_after = nll_at(log_t).item()
        temperature = torch.exp(log_t).item()
    converged = len(steps) >= 2 and abs(steps[-1] - steps[-2]) < 1e-9 and nll_after <= nll_before
    return {
        "temperature": temperature,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "nll_per_step": steps,
        "converged": converged,
    }


def scaled_confidence(logits: torch.Tensor, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    """Top intent index and top probability after dividing the logits by T."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    probs = torch.softmax(logits.to(torch.float64) / temperature, dim=1)
    top_prob, top_index = probs.max(dim=1)
    return top_index.numpy(), top_prob.numpy()


def _bin_stats(lower: float, upper: float, conf: np.ndarray, correct: np.ndarray) -> dict:
    count = len(conf)
    return {
        "lower": float(lower),
        "upper": float(upper),
        "count": count,
        "accuracy": float(correct.mean()) if count else None,
        "confidence": float(conf.mean()) if count else None,
    }


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, scheme: str) -> dict:
    """ECE and per-bin stats; scheme is "equal_mass_10" or "equal_width_15"."""
    if scheme not in ("equal_mass_10", "equal_width_15"):
        raise ValueError(f"unknown scheme {scheme!r}")
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    n = len(confidence)
    bins: list[dict] = []
    if scheme == "equal_mass_10":
        order = np.argsort(confidence, kind="stable")
        for chunk in np.array_split(order, 10):
            c = confidence[chunk]
            bins.append(
                _bin_stats(c.min(), c.max(), c, correct[chunk])
                if len(chunk)
                else _bin_stats(0.0, 0.0, c, c)
            )
    else:
        # the edges are i / 15 exactly as the bins state them; 1.0 falls past the last edge
        index = np.searchsorted(np.arange(1, 15) / 15, confidence, side="right")
        for i in range(15):
            mask = index == i
            bins.append(_bin_stats(i / 15, (i + 1) / 15, confidence[mask], correct[mask]))
    ece = sum(b["count"] / n * abs(b["accuracy"] - b["confidence"]) for b in bins if b["count"])
    return {"ece": float(ece), "bins": bins}


def brier_score(probabilities: np.ndarray, gold: np.ndarray) -> float:
    """Mean over rows of the summed squared gap between probabilities and the one-hot gold."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    onehot = np.zeros_like(probabilities)
    onehot[np.arange(len(gold)), np.asarray(gold, dtype=np.int64)] = 1.0
    return float(((probabilities - onehot) ** 2).sum(axis=1).mean())


def keep_threshold(confidence: np.ndarray, keep: float = 0.95) -> float:
    """The k-th largest confidence, k = ceil(keep * n); rows with confidence >= it are kept."""
    confidence = np.asarray(confidence, dtype=np.float64)
    if len(confidence) == 0 or not 0 < keep <= 1:
        raise ValueError(
            f"need a non-empty array and keep in (0, 1]; got n={len(confidence)}, keep={keep}"
        )
    k = math.ceil(keep * len(confidence))
    return float(np.sort(confidence)[::-1][k - 1])


def threshold_performance(
    confidence: np.ndarray, in_list: np.ndarray, correct: np.ndarray, threshold: float
) -> dict:
    """Counts of kept and sent-to-reception rows; off-list rows below the threshold are caught."""
    confidence = np.asarray(confidence, dtype=np.float64)
    in_list = np.asarray(in_list, dtype=bool)
    correct = np.asarray(correct).astype(bool)
    kept = confidence >= threshold
    n_in = int(in_list.sum())
    n_off = int((~in_list).sum())
    to_reception = in_list & ~kept
    caught = int((~in_list & ~kept).sum())
    return {
        "in_list_kept": int((in_list & kept).sum()),
        "in_list_to_reception": int(to_reception.sum()),
        "in_list_kept_pct": 100.0 * int((in_list & kept).sum()) / n_in if n_in else 0.0,
        "in_list_to_reception_wrong": int((to_reception & ~correct).sum()),
        "in_list_to_reception_right": int((to_reception & correct).sum()),
        "off_list_caught": caught,
        "off_list_missed": n_off - caught,
        "off_list_caught_pct": 100.0 * caught / n_off if n_off else 0.0,
    }
