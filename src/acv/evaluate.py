"""Metrics used for every model, so all results are comparable."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

LABELS = ("negative", "neutral", "positive")


def _encode(labels: Sequence[str]) -> np.ndarray:
    unknown = set(labels) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")
    return np.array([LABELS.index(label) for label in labels])


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    size = len(LABELS)
    return np.bincount(y_true * size + y_pred, minlength=size**2).reshape(size, size)


def _f1_per_class(confusion: np.ndarray) -> np.ndarray:
    # F1 = 2 * correct / (times it was true + times it was predicted)
    total = confusion.sum(axis=1) + confusion.sum(axis=0)
    return 2 * np.diag(confusion) / np.maximum(total, 1)


def evaluate(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    """Score predictions. Confusion matrix rows are true labels, in LABELS order."""
    confusion = _confusion(_encode(y_true), _encode(y_pred))
    f1 = _f1_per_class(confusion)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(np.trace(confusion) / confusion.sum()),
        "f1_per_class": dict(zip(LABELS, f1.tolist(), strict=True)),
        "confusion_matrix": confusion.tolist(),
        "n": int(confusion.sum()),
    }


def bootstrap_macro_f1(
    y_true: Sequence[str], y_pred: Sequence[str], n_resamples: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% interval: how much Macro-F1 would move with a different sample of messages."""
    true, pred = _encode(y_true), _encode(y_pred)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_resamples):
        sample = rng.integers(0, len(true), len(true))
        scores.append(_f1_per_class(_confusion(true[sample], pred[sample])).mean())
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def macro_f1(confusion_matrix: Sequence[Sequence[int]]) -> float:
    return float(_f1_per_class(np.array(confusion_matrix)).mean())


def complaint_scores(confusion_matrix: Sequence[Sequence[int]]) -> dict[str, float]:
    """Share of the complaints that were caught, and how often "negative" was right."""
    negative = LABELS.index("negative")
    caught = confusion_matrix[negative][negative]
    return {
        "negative_recall": caught / max(1, sum(confusion_matrix[negative])),
        "negative_precision": caught / max(1, sum(row[negative] for row in confusion_matrix)),
    }


def bootstrap_difference(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_other: Sequence[str],
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% interval of Macro-F1 of the first model minus the other, on the same messages.

    If it includes 0, the messages do not show which model is better.
    """
    true, pred, other = _encode(y_true), _encode(y_pred), _encode(y_other)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_resamples):
        sample = rng.integers(0, len(true), len(true))
        first, second = (
            _f1_per_class(_confusion(true[sample], predicted[sample])).mean()
            for predicted in (pred, other)
        )
        differences.append(first - second)
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def save_report(
    path: Path,
    *,
    model: str,
    split: str,
    data_version: str,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    params: dict,
    **details,
) -> dict:
    """Write one model's scores with everything needed to compare it later."""
    report = {
        "model": model,
        "split": split,
        "data_version": data_version,
        "params": params,
        **evaluate(y_true, y_pred),
        "macro_f1_95ci": bootstrap_macro_f1(y_true, y_pred),
        **details,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
