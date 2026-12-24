import pytest

from acv.evaluate import LABELS, bootstrap_macro_f1, evaluate


def test_perfect_predictions_score_one():
    y = ["negative", "neutral", "positive", "neutral"]

    assert evaluate(y, y)["macro_f1"] == 1.0


def test_macro_f1_gives_every_class_the_same_weight():
    # 8 neutral, 1 negative, 1 positive; a model that always says neutral is
    # 80% accurate but useless, and Macro-F1 has to show that.
    y_true = ["neutral"] * 8 + ["negative", "positive"]
    y_pred = ["neutral"] * 10

    result = evaluate(y_true, y_pred)

    assert result["accuracy"] == pytest.approx(0.8)
    assert result["macro_f1"] == pytest.approx((0 + 8 / 9 + 0) / 3)


def test_confusion_matrix_rows_are_true_labels_in_fixed_order():
    result = evaluate(["negative", "negative", "positive"], ["neutral", "negative", "positive"])

    assert LABELS == ("negative", "neutral", "positive")
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 0, 0], [0, 0, 1]]


def test_unknown_label_is_rejected_instead_of_silently_ignored():
    with pytest.raises(ValueError, match="POS"):
        evaluate(["positive"], ["POS"])


def test_bootstrap_interval_contains_the_score_and_is_repeatable():
    y_true = ["negative", "neutral", "positive"] * 60
    y_pred = ["negative", "neutral", "neutral"] * 30 + ["negative", "neutral", "positive"] * 30
    score = evaluate(y_true, y_pred)["macro_f1"]

    low, high = bootstrap_macro_f1(y_true, y_pred, n_resamples=200, seed=0)

    assert low < score < high
    assert (low, high) == bootstrap_macro_f1(y_true, y_pred, n_resamples=200, seed=0)
