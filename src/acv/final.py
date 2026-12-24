"""Final comparison of all models, on the test split and on real customer messages.

The Kaggle notebook writes probabilities only. Labels stay here, and are used once.

Run with: python -m acv.final
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from acv.customers import LABELS_FILE, TUNING_LABELS_FILE, load_messages
from acv.data import MANIFEST_FILE, load_split
from acv.decision import COMPLAINTS_TO_CATCH, choose_negative_threshold, decide
from acv.evaluate import (
    LABELS,
    bootstrap_difference,
    bootstrap_macro_f1,
    complaint_scores,
    evaluate,
)
from acv.predictor import CONFIG_FILE, Predictor

FINAL_DIR = Path("models/kaggle-final-v1/final")
SERVING_DIR = Path("models/serving")
REPORT_FILE = Path("reports/final/results.json")

# The exported file, exactly as it is inside the API image. All others are for comparison.
SERVED = "served"
FINE_TUNED = {
    "camelbert-mix-v2": "camelbert-mix-labelled-llm-seed0",  # the served model before export
    "camelbert-mix-v2-no-llm-labels": "camelbert-mix-labelled-seed0",
    "marbertv2-v2": "marbertv2-labelled-llm-seed1",
    "camelbert-mix-v1": "camelbert-mix-lr2e-05-seed2",
    "marbertv2-v1": "marbertv2-lr5e-05-seed0",
}
READY_MADE = "camelbert-ready-made"
# The LLMs saw 1,000 validation messages in an earlier run, with the same prompt.
LLM_VALIDATION = {
    "jais-3-7b": Path("models/kaggle-llm-v1/llm/jais-3-7b-no-examples-1000.parquet"),
    "qwen3.8-27b-4bit": Path("models/kaggle-llm-v1/llm/qwen3.8-27b-4bit-12-examples-1000.parquet"),
}
TFIDF_FILES = {
    "tfidf-v1": Path("models/tfidf.joblib"),
    "tfidf-v2": Path("models/tfidf-customers.joblib"),
}

# Where each test takes its thresholds from. These messages are never scored.
THRESHOLDS_FROM = {"test": "validation", "customers": "tuning"}
MOST_LIKELY = "most likely"
CATCH_COMPLAINTS = f"{COMPLAINTS_TO_CATCH:.0%} of complaints"

# Written down before the test was opened. Every other difference is only descriptive.
# The old CAMeLBERT needs its threshold on customer messages: it was the best before v2.
HEADLINES = (
    ("customers", (SERVED, MOST_LIKELY), ("camelbert-mix-v1", CATCH_COMPLAINTS)),
    ("test", (SERVED, MOST_LIKELY), ("marbertv2-v1", MOST_LIKELY)),
)

Predictions = dict[str, pd.DataFrame]


def compare(models: dict[str, Predictions], labels: Predictions, ours: str) -> list[dict]:
    """Score every model on both tests, with its most likely label and with a threshold."""
    rows = []
    for dataset in THRESHOLDS_FROM:
        truth = labels[dataset]["label"].tolist()
        for rule in (MOST_LIKELY, CATCH_COMPLAINTS):
            answers = {
                model: _answers(model, predictions, labels, dataset, rule)
                for model, predictions in models.items()
            }
            for model, (predicted, details) in answers.items():
                difference = bootstrap_difference(truth, answers[ours][0], predicted)
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "rule": rule,
                        **details,
                        **_scores(truth, predicted),
                        "ours_minus_this_95ci": difference,
                    }
                )
    return rows


def head_to_head(
    models: dict[str, Predictions],
    labels: Predictions,
    dataset: str,
    first: tuple[str, str],
    other: tuple[str, str],
) -> dict:
    """Compare two models on the same messages, each with the rule it would really use."""
    truth = labels[dataset]["label"].tolist()
    result, predicted = {"dataset": dataset}, []
    for side, (model, rule) in (("first", first), ("other", other)):
        answers, details = _answers(model, models[model], labels, dataset, rule)
        predicted.append(answers)
        result[side] = {"model": model, "rule": rule, **details, **_scores(truth, answers)}
    result["first_minus_other"] = result["first"]["macro_f1"] - result["other"]["macro_f1"]
    result["first_minus_other_95ci"] = bootstrap_difference(truth, *predicted)
    return result


def _scores(truth: list[str], answers: list[str]) -> dict:
    scores = evaluate(truth, answers)
    return {
        **scores,
        "macro_f1_95ci": bootstrap_macro_f1(truth, answers),
        **complaint_scores(scores["confusion_matrix"]),
    }


def _answers(
    model: str, predictions: Predictions, labels: Predictions, dataset: str, rule: str
) -> tuple[list[str], dict]:
    threshold = None
    if rule == CATCH_COMPLAINTS:
        threshold = _threshold(model, THRESHOLDS_FROM[dataset], predictions, labels)
    probabilities = _probabilities(model, dataset, predictions[dataset], labels[dataset])
    answers, _ = decide(probabilities, LABELS, threshold)
    return answers, {} if threshold is None else {"negative_threshold": threshold}


def _threshold(model: str, dataset: str, predictions: Predictions, labels: Predictions) -> float:
    # An LLM classified only a part of validation, so its labels are looked up by id.
    known = labels[dataset][labels[dataset]["id"].isin(predictions[dataset]["id"])]
    probabilities = _probabilities(model, dataset, predictions[dataset], known)
    return choose_negative_threshold(
        probabilities[:, LABELS.index("negative")], known["label"], COMPLAINTS_TO_CATCH
    )


def _probabilities(model: str, dataset: str, predictions: pd.DataFrame, labels: pd.DataFrame):
    """Rows in the order of the labels. An LLM also wants other words, so rows are scaled."""
    missing = set(labels["id"]) - set(predictions["id"])
    if missing:
        raise ValueError(f"{model} has no predictions for {dataset}: {len(missing)} missing")
    values = predictions.set_index("id").loc[labels["id"], list(LABELS)].to_numpy(dtype=float)
    return values / values.sum(axis=1, keepdims=True)


def _saved_predictions(model: str) -> Predictions:
    """What the Kaggle notebook wrote. One file holds all 400 customer messages."""
    read = {name: FINAL_DIR / f"{model}-{name}.parquet" for name in ("test", "customers")}
    read["validation"] = LLM_VALIDATION.get(model, FINAL_DIR / f"{model}-validation.parquet")
    read["tuning"] = read["customers"]
    return {dataset: pd.read_parquet(path) for dataset, path in read.items()}


def _local_predictions(classify, texts: Predictions) -> Predictions:
    """`classify` returns one column per label, in LABELS order."""
    found = {
        dataset: pd.DataFrame(classify(rows["text"].tolist()), columns=list(LABELS)).assign(
            id=rows["id"].tolist()
        )
        for dataset, rows in texts.items()
    }
    return {**found, "tuning": found["customers"]}


def _served_model(texts: list[str]) -> list[list[float]]:
    answers = Predictor(SERVING_DIR).predict(texts)
    return [[answer.probabilities[label] for label in LABELS] for answer in answers]


def main() -> None:
    labels = {
        "validation": load_split("validation"),
        "test": load_split("test", final_evaluation=True),
        "customers": pd.read_csv(LABELS_FILE),
        "tuning": pd.read_csv(TUNING_LABELS_FILE),
    }
    texts = {
        "validation": labels["validation"],
        "test": labels["test"],
        "customers": load_messages(),
    }
    models = {
        model: _saved_predictions(model) for model in (*FINE_TUNED, READY_MADE, *LLM_VALIDATION)
    }
    models[SERVED] = _local_predictions(_served_model, texts)
    for name, file in TFIDF_FILES.items():
        tfidf = joblib.load(file)
        order = [list(tfidf.classes_).index(label) for label in LABELS]
        models[name] = _local_predictions(
            lambda rows, tfidf=tfidf, order=order: tfidf.predict_proba(rows)[:, order], texts
        )
    report = {
        "data_version": json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))["version"],
        "served_model": json.loads((SERVING_DIR / CONFIG_FILE).read_text(encoding="utf-8")),
        "headlines": [head_to_head(models, labels, *plan) for plan in HEADLINES],
        "speed": json.loads((FINAL_DIR / "speed.json").read_text(encoding="utf-8")),
        "results": compare(models, labels, SERVED),
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for result in report["headlines"]:
        print(json.dumps(result))
    columns = ["dataset", "rule", "model", "macro_f1", "negative_recall", "negative_precision"]
    table = pd.DataFrame(report["results"]).sort_values(
        ["dataset", "rule", "macro_f1"], ascending=[True, True, False]
    )
    print(table[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
