"""Compare PyTorch with ONNX on this machine's processor: same answers? how much faster?

Run with: python -m acv.benchmark <trained model folder> <exported folder> [<exported folder> ...]
"""

import argparse
import json
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from acv.decision import decide
from acv.evaluate import LABELS, complaint_scores, evaluate
from acv.predictor import CONFIG_FILE, MODEL_FILE, Predictor

REPORT_FILE = Path("reports/serving/results.json")
THREADS = 4  # a small server, not a whole laptop
SPEED_MESSAGES = 300
WARM_UP = 10


def measure_speed(classify: Callable, texts: Sequence[str], batch_size: int = 32) -> dict:
    """Time every message alone, as /predict gets them, and then in batches."""
    for text in texts[:WARM_UP]:
        classify([text])
    alone = []
    for text in texts:
        start = time.perf_counter()
        classify([text])
        alone.append((time.perf_counter() - start) * 1000)
    start = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        classify(texts[i : i + batch_size])
    seconds = time.perf_counter() - start
    return {
        "alone_ms_p50": float(np.percentile(alone, 50)),
        "alone_ms_p95": float(np.percentile(alone, 95)),
        "batch_messages_per_second": len(texts) / seconds,
    }


def _pytorch(folder: Path) -> Callable[[Sequence[str]], np.ndarray]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from acv.train import predict_probabilities

    torch.set_num_threads(THREADS)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    order = [model.config.label2id[label] for label in LABELS]
    return lambda texts: predict_probabilities(model, tokenizer, texts, batch_size=32)[:, order]


def _onnx(folder: Path) -> Callable[[Sequence[str]], np.ndarray]:
    predictor = Predictor(folder, threads=THREADS)

    def classify(texts: Sequence[str]) -> np.ndarray:
        answers = predictor.predict(texts)
        return np.array([[answer.probabilities[label] for label in LABELS] for answer in answers])

    return classify


def main() -> None:
    import pandas as pd

    from acv.customers import TUNING_LABELS_FILE, load_messages
    from acv.data import load_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trained", type=Path)
    parser.add_argument("exported", type=Path, nargs="+")
    args = parser.parse_args()

    tuning = pd.read_csv(TUNING_LABELS_FILE).merge(
        load_messages()[["id", "text"]], on="id", validate="one_to_one"
    )
    validation = load_split("validation").sample(1500, random_state=0)
    speed_texts = validation["text"].tolist()[:SPEED_MESSAGES]
    threshold = json.loads((args.trained / CONFIG_FILE).read_text(encoding="utf-8")).get(
        "negative_threshold"
    )

    candidates = {"PyTorch": (_pytorch(args.trained), args.trained / "model.safetensors")}
    for folder in args.exported:
        weights = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))["weights"]
        candidates[f"ONNX {weights}"] = (_onnx(folder), folder / MODEL_FILE)
    rows, reference = [], {}
    for name, (classify, file) in candidates.items():
        row = {"model": name, "megabytes": file.stat().st_size / 1e6}
        row |= measure_speed(classify, speed_texts)
        for dataset, messages in (("customer_tuning", tuning), ("asad_validation", validation)):
            probabilities = classify(messages["text"].tolist())
            answers, _ = decide(probabilities, LABELS, threshold)
            scores = evaluate(messages["label"].tolist(), answers)
            base_probabilities, base_answers = reference.setdefault(
                dataset, (probabilities, answers)
            )
            row[dataset] = {
                "macro_f1": scores["macro_f1"],
                **complaint_scores(scores["confusion_matrix"]),
                "n": scores["n"],
                "changed_answers": sum(a != b for a, b in zip(answers, base_answers, strict=True)),
                "largest_probability_gap": float(np.abs(probabilities - base_probabilities).max()),
            }
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {"processor": platform.processor(), "threads": THREADS, "results": rows}
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
