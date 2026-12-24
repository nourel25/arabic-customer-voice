"""Turn probabilities into a label, catching a chosen share of the complaints.

A missed complaint costs more than an extra message to review, so "negative" does not
need to be the most likely label. It only needs to pass a threshold, chosen on validation.

Run with: python -m acv.decision models/kaggle-train-v1/runs/marbertv2-lr5e-05-seed0
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from acv.evaluate import LABELS, save_report

if TYPE_CHECKING:  # the API uses this module too, and its image has no pandas
    import pandas as pd

COMPLAINTS_TO_CATCH = 0.80
REPORT_DIR = Path("reports/threshold")
# One complaint is always exactly on the border, and computers round differently.
ROUNDING_MARGIN = 0.999


def choose_negative_threshold(
    negative_probability: Sequence[float], labels: Sequence[str], recall: float
) -> float:
    """Highest threshold that safely catches at least this share of the negative messages."""
    scores = np.asarray(negative_probability)[np.asarray(labels) == "negative"]
    if not len(scores):
        raise ValueError("There are no negative messages to choose a threshold from")
    needed = math.ceil(recall * len(scores) - 1e-9)  # 0.55 * 100 is a bit more than 55
    return float(np.sort(scores)[::-1][needed - 1]) * ROUNDING_MARGIN


def decide(
    probabilities: np.ndarray, names: Sequence[str], negative_threshold: float | None = None
) -> tuple[list[str], np.ndarray]:
    """Return a label and its probability for every row. Columns follow `names`."""
    scores = probabilities.copy()
    if negative_threshold is not None:
        negative = list(names).index("negative")
        caught = probabilities[:, negative] >= negative_threshold
        scores[:, negative] = np.where(caught, np.inf, -np.inf)
    chosen = scores.argmax(axis=1)
    return [names[i] for i in chosen], probabilities[np.arange(len(chosen)), chosen]


def set_threshold(
    model_dir: Path, validation: pd.DataFrame, data_version: str, recall: float, report_path: Path
) -> dict:
    """Choose the threshold on validation and save it inside the model's own config."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from acv.train import predict_probabilities

    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    probabilities = predict_probabilities(model, tokenizer, validation["text"].tolist())
    names = [model.config.id2label[i] for i in range(len(LABELS))]
    labels = validation["label"].tolist()
    threshold = choose_negative_threshold(probabilities[:, names.index("negative")], labels, recall)
    predicted, _ = decide(probabilities, names, threshold)

    caught = sum(p == t == "negative" for p, t in zip(predicted, labels, strict=True))
    report = save_report(
        report_path,
        model=model_dir.parent.name,
        split="validation",
        data_version=data_version,
        y_true=labels,
        y_pred=predicted,
        params={"negative_threshold": threshold, "complaints_to_catch": recall},
        negative_recall=caught / labels.count("negative"),
        negative_precision=caught / predicted.count("negative"),
    )
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["negative_threshold"] = threshold
    text = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    config_path.write_text(text, encoding="utf-8", newline="\n")
    return report


def main() -> None:
    from acv.data import MANIFEST_FILE, load_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="folder of a finished training run")
    parser.add_argument("--recall", type=float, default=COMPLAINTS_TO_CATCH)
    arguments = parser.parse_args()
    report = set_threshold(
        arguments.run / "model",
        load_split("validation"),
        json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))["version"],
        recall=arguments.recall,
        report_path=REPORT_DIR / f"{arguments.run.name}.json",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
