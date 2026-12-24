"""Baselines our fine-tuned model has to beat, scored on the validation split.

Run with: python -m acv.baselines tfidf
          python -m acv.baselines camelbert
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline, make_union

from acv.data import MANIFEST_FILE, load_split
from acv.evaluate import evaluate, save_report
from acv.text import MASK_TOKENS

REPORT_DIR = Path("reports/baselines")
MODEL_DIR = Path("models")
TWEET_LABELS = MODEL_DIR / "kaggle-label-tweets-v1" / "labels"

TFIDF_GRID = [
    {"C": C, "class_weight": class_weight}
    for class_weight in (None, "balanced")
    for C in (1.0, 3.0, 10.0, 30.0)
]

CAMELBERT = {
    "model": "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment",
    # Same weights as the main branch, in the safe format that newer versions require.
    "revision": "53c6f0f9f64dc756eb7fbc7aeb6cc2078edf7775",
}


def tune_tfidf(
    train: pd.DataFrame, validation: pd.DataFrame, grid: Sequence[dict]
) -> tuple[Pipeline, list[dict]]:
    """Train one model per setting and keep the best Macro-F1 on validation."""
    # Words catch meaning; pieces of words catch spelling variants and dialect.
    features = make_union(
        TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=5,
            max_features=100_000,
            sublinear_tf=True,
        ),
    )
    train_features = features.fit_transform(train["text"])
    validation_features = features.transform(validation["text"])

    classifiers, trials = [], []
    for setting in grid:
        classifier = LogisticRegression(max_iter=1000, **setting)
        classifier.fit(train_features, train["label"])
        score = evaluate(validation["label"], classifier.predict(validation_features))["macro_f1"]
        classifiers.append(classifier)
        trials.append({**setting, "macro_f1": score})

    best = max(range(len(trials)), key=lambda i: trials[i]["macro_f1"])
    return make_pipeline(features, classifiers[best]), trials


def strip_mask_tokens(text: str) -> str:
    return " ".join(MASK_TOKENS.sub(" ", text).split())


def predict_transformer(texts: Sequence[str], model: str, revision: str) -> list[str]:
    """Classify texts on CPU with a ready-made Hugging Face model."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from acv.train import predict_labels

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    classifier = AutoModelForSequenceClassification.from_pretrained(model, revision=revision)
    return predict_labels(classifier, tokenizer, texts, batch_size=32, max_length=128)[0]


def _train_with_customers() -> pd.DataFrame:
    """The same messages that the served model learned from."""
    from acv.customer_data import DATA_FILE, TWEETS_FILE, agreed_labels, mix_writing_styles

    answers = [pd.read_parquet(path) for path in sorted(TWEET_LABELS.glob("*-tweets.parquet"))]
    parts = [
        load_split("train"),
        pd.read_parquet(DATA_FILE),
        agreed_labels(pd.read_parquet(TWEETS_FILE), answers),
    ]
    rows = pd.concat([part[["id", "text", "label"]] for part in parts], ignore_index=True)
    return mix_writing_styles(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", choices=["majority", "tfidf", "tfidf-customers", "camelbert"])
    baseline = parser.parse_args().baseline

    validation = load_split("validation")
    if baseline == "majority":
        predictions, params = ["neutral"] * len(validation), {}
    elif baseline == "tfidf":
        model, trials = tune_tfidf(load_split("train"), validation, TFIDF_GRID)
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_DIR / "tfidf.joblib", compress=3)
        predictions, params = (
            list(model.predict(validation["text"])),
            {
                "chosen": max(trials, key=lambda trial: trial["macro_f1"]),
                "trials": trials,
            },
        )
    elif baseline == "tfidf-customers":
        setting = json.loads((REPORT_DIR / "tfidf.json").read_text(encoding="utf-8"))["params"]
        params = {key: setting["chosen"][key] for key in ("C", "class_weight")}
        model, _ = tune_tfidf(_train_with_customers(), validation, [params])
        joblib.dump(model, MODEL_DIR / "tfidf-customers.joblib", compress=3)
        predictions = list(model.predict(validation["text"]))
        params["trained_on"] = "ASAD, customer messages and LLM-labelled tweets"
    else:
        texts = [strip_mask_tokens(text) for text in validation["text"]]
        predictions, params = predict_transformer(texts, **CAMELBERT), CAMELBERT

    report = save_report(
        REPORT_DIR / f"{baseline}.json",
        model=baseline,
        split="validation",
        data_version=json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))["version"],
        y_true=list(validation["label"]),
        y_pred=predictions,
        params=params,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
