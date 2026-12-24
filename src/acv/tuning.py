"""Compare models on the customer messages kept for choosing, never on the test.

The current models are the ones trained on ASAD only. The new ones also saw customer
messages, and were trained by `notebooks/train_customers`.

Run with: python -m acv.tuning
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from acv.customers import TUNING_LABELS_FILE, load_messages, split_messages
from acv.decision import COMPLAINTS_TO_CATCH, choose_negative_threshold, decide
from acv.evaluate import LABELS, bootstrap_macro_f1, complaint_scores, evaluate

CURRENT_DIR = Path("models/kaggle-train-v1/runs")
NEW_DIR = Path("models/kaggle-train-customers-v1")
REPORT_FILE = Path("reports/tuning/results.json")
FOLDS = 5


def threshold_without_peeking(
    probabilities: np.ndarray, labels: list[str], recall: float
) -> list[str]:
    """Answer every message with a threshold chosen on the other four fifths of the messages."""
    truth, answers = np.array(labels), np.empty(len(labels), dtype=object)
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=0)
    for others, fold in folds.split(probabilities, truth):
        negative = probabilities[others, LABELS.index("negative")]
        threshold = choose_negative_threshold(negative, truth[others], recall)
        answers[fold], _ = decide(probabilities[fold], LABELS, threshold)
    return answers.tolist()


def score_candidate(predictions: pd.DataFrame, labels: pd.DataFrame) -> tuple[dict, dict]:
    """Scores with the most likely label, and with a threshold for customer complaints."""
    values = predictions.set_index("id").loc[labels["id"], list(LABELS)].to_numpy(dtype=float)
    truth = labels["label"].tolist()
    negative = values[:, LABELS.index("negative")]

    def score(rule: str, answers: list[str], **details) -> dict:
        scores = evaluate(truth, answers)
        return {
            "rule": rule,
            **details,
            **scores,
            "macro_f1_95ci": bootstrap_macro_f1(truth, answers),
            **complaint_scores(scores["confusion_matrix"]),
        }

    return (
        score("most likely", decide(values, LABELS)[0]),
        score(
            f"{COMPLAINTS_TO_CATCH:.0%} of customer complaints",
            threshold_without_peeking(values, truth, COMPLAINTS_TO_CATCH),
            # The one to use later. The scores above come from the five others.
            negative_threshold=choose_negative_threshold(negative, truth, COMPLAINTS_TO_CATCH),
        ),
    )


def _current_model_predictions(run: Path, messages: pd.DataFrame) -> pd.DataFrame:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from acv.train import predict_probabilities

    model = AutoModelForSequenceClassification.from_pretrained(run / "model")
    tokenizer = AutoTokenizer.from_pretrained(run / "model")
    names = [model.config.id2label[i] for i in range(len(LABELS))]
    values = predict_probabilities(model, tokenizer, messages["text"].tolist())
    return pd.DataFrame(values, columns=names).assign(id=messages["id"].tolist())


def main() -> None:
    labels = pd.read_csv(TUNING_LABELS_FILE)
    _, messages = split_messages(load_messages())
    candidates = []
    for run in sorted(CURRENT_DIR.iterdir()):
        report = json.loads(Path(f"reports/training/{run.name}.json").read_text(encoding="utf-8"))
        candidates.append((run.name, "current", report, _current_model_predictions(run, messages)))
    for path in sorted(NEW_DIR.glob("probabilities/*-tuning.parquet")):
        name = path.stem.removesuffix("-tuning")
        report = json.loads((NEW_DIR / "runs" / name / "report.json").read_text(encoding="utf-8"))
        candidates.append((name, "with customers", report, pd.read_parquet(path)))

    rows = [
        {"model": name, "data": data, "asad_macro_f1": report["macro_f1"], **scores}
        for name, data, report, predictions in candidates
        for scores in score_candidate(predictions, labels)
    ]
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    table["f1_neutral"] = [scores["neutral"] for scores in table["f1_per_class"]]
    columns = ["model", "rule", "macro_f1", "negative_recall", "negative_precision", "f1_neutral"]
    print(table[[*columns, "asad_macro_f1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
