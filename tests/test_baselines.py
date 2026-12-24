import json

import pandas as pd
import pytest

from acv.baselines import strip_mask_tokens, tune_tfidf
from acv.evaluate import save_report


@pytest.fixture
def messages():
    phrases = {
        "negative": ["الخدمة سيئة جدا", "تأخير وزفت", "أسوأ تجربة سيئة"],
        "neutral": ["متى يفتح الفرع", "كم سعر الباقة", "وين موقع الفرع"],
        "positive": ["شكرا خدمة ممتازة", "تجربة رائعة شكرا", "ممتازة ورائعة"],
    }
    copies = {"negative": 4, "neutral": 20, "positive": 4}  # mostly neutral, like ASAD
    rows = [(t, label) for label, texts in phrases.items() for t in texts * copies[label]]
    return pd.DataFrame(rows, columns=["text", "label"])


def test_tuning_returns_the_setting_that_scored_best_on_validation(messages):
    # C=1e-6 is so restricted that it always answers neutral; C=10 can learn.
    grid = [{"C": 1e-6, "class_weight": None}, {"C": 10.0, "class_weight": None}]

    model, trials = tune_tfidf(messages, messages, grid)

    assert [trial["C"] for trial in trials] == [1e-6, 10.0]
    assert trials[1]["macro_f1"] > trials[0]["macro_f1"]
    assert list(model.predict(["خدمة ممتازة شكرا", "تأخير زفت"])) == ["positive", "negative"]


def test_report_records_what_is_needed_to_compare_models_later(tmp_path):
    path = tmp_path / "reports" / "model.json"

    save_report(
        path,
        model="tfidf",
        split="validation",
        data_version="asad-123",
        y_true=["negative", "neutral", "positive"],
        y_pred=["negative", "neutral", "neutral"],
        params={"C": 1.0},
    )

    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["model"] == "tfidf"
    assert report["split"] == "validation"
    assert report["data_version"] == "asad-123"
    assert report["params"] == {"C": 1.0}
    assert report["macro_f1"] == pytest.approx((1 + 2 / 3 + 0) / 3)
    assert report["macro_f1_95ci"][0] <= report["macro_f1"] <= report["macro_f1_95ci"][1]


def test_mask_tokens_are_hidden_from_a_model_that_never_saw_them():
    assert strip_mask_tokens("USER الطلب NUM تأخر URL") == "الطلب تأخر"
