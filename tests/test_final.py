import numpy as np
import pandas as pd
import pytest

from acv.decision import choose_negative_threshold
from acv.final import (
    CATCH_COMPLAINTS,
    FINE_TUNED,
    HEADLINES,
    LLM_VALIDATION,
    MOST_LIKELY,
    SERVED,
    TFIDF_FILES,
    compare,
    head_to_head,
)

LABELS = ["negative", "neutral", "positive"]


def answers(labels, start=0):
    return pd.DataFrame({"id": [f"m{start + i}" for i in range(len(labels))], "label": labels})


def predictions(labels, right, total=1.0):
    """Give the true label this probability. `total` below 1 is how the LLMs answer."""
    rows = np.full((len(labels), 3), (1 - right) / 2)
    rows[np.arange(len(labels)), [LABELS.index(label) for label in labels["label"]]] = right
    return pd.DataFrame(rows * total, columns=LABELS).assign(id=labels["id"].tolist())


@pytest.fixture
def labels():
    return {
        "validation": answers(LABELS * 20),
        "test": answers(LABELS * 20, start=100),
        "tuning": answers(["negative", "neutral"] * 10, start=300),
        "customers": answers(["negative", "positive"] * 10, start=200),
    }


@pytest.fixture
def models(labels):
    return {
        "ours": {name: predictions(rows, right=0.9) for name, rows in labels.items()},
        "weak": {name: predictions(rows, right=0.2) for name, rows in labels.items()},
    }


def row(rows, model, dataset, rule):
    found = [r for r in rows if (r["model"], r["dataset"], r["rule"]) == (model, dataset, rule)]
    assert len(found) == 1
    return found[0]


def test_every_model_is_scored_on_both_sets_with_both_rules(models, labels):
    rows = compare(models, labels, ours="ours")

    assert len(rows) == 2 * 2 * 2
    ours = row(rows, "ours", "test", "most likely")
    assert (ours["macro_f1"], ours["n"]) == (1.0, 60)
    assert row(rows, "weak", "test", "most likely")["macro_f1"] < 0.5


def test_threshold_comes_from_validation_never_from_the_scored_messages(models, labels):
    shifted = models["ours"]["test"].copy()
    shifted[LABELS] = [[0.05, 0.9, 0.05]] * len(shifted)
    models["ours"]["test"] = shifted

    result = row(compare(models, labels, ours="ours"), "ours", "test", "80% of complaints")

    expected = choose_negative_threshold(
        models["ours"]["validation"]["negative"], labels["validation"]["label"], recall=0.8
    )
    assert result["negative_threshold"] == pytest.approx(expected)
    assert result["negative_recall"] == 0  # and it is reported, however bad


def test_threshold_for_customers_comes_from_the_tuning_messages(models, labels):
    calm = models["ours"]["tuning"].copy()
    calm["negative"] = calm["negative"] * 0.3  # customers complain more calmly than tweets
    models["ours"]["tuning"] = calm

    rows = compare(models, labels, ours="ours")

    on_customers, on_test = (
        row(rows, "ours", dataset, "80% of complaints")["negative_threshold"]
        for dataset in ("customers", "test")
    )
    scaled = calm[LABELS].div(calm[LABELS].sum(axis=1), axis=0)["negative"]
    expected = choose_negative_threshold(scaled, labels["tuning"]["label"], recall=0.8)
    assert on_customers == pytest.approx(expected)
    assert on_customers < on_test


def test_llm_probabilities_that_do_not_add_up_to_one_are_scaled_first(models, labels):
    models["llm"] = {name: predictions(rows, 0.9, total=0.3) for name, rows in labels.items()}

    rows = compare(models, labels, ours="ours")

    for rule in ("most likely", "80% of complaints"):
        llm, ours = (row(rows, model, "customers", rule) for model in ("llm", "ours"))
        assert llm["confusion_matrix"] == ours["confusion_matrix"]
        assert llm.get("negative_threshold") == pytest.approx(ours.get("negative_threshold"))


def test_order_of_predictions_does_not_matter(models, labels):
    models["weak"]["test"] = models["ours"]["test"].sample(frac=1, random_state=3)

    result = row(compare(models, labels, ours="ours"), "weak", "test", "most likely")

    assert result["macro_f1"] == 1.0


def test_missing_predictions_are_an_error_not_a_smaller_test(models, labels):
    models["weak"]["test"] = models["weak"]["test"].iloc[1:]

    with pytest.raises(ValueError, match="weak.*test.*1"):
        compare(models, labels, ours="ours")


def test_difference_is_ours_minus_the_other_on_the_same_messages(models, labels):
    rows = compare(models, labels, ours="ours")

    low, high = row(rows, "weak", "test", "most likely")["ours_minus_this_95ci"]
    assert 0.5 < low <= high <= 1
    assert row(rows, "ours", "test", "most likely")["ours_minus_this_95ci"] == (0, 0)


def test_head_to_head_lets_each_model_use_its_own_rule(models, labels):
    """The served model needs no threshold. The old one is only useful with one."""
    calm = models["weak"]["customers"].copy()
    calm[LABELS] = [[0.3, 0.6, 0.1]] * 10 + [[0.05, 0.15, 0.8]] * 10
    calm["id"] = labels["customers"].sort_values("label")["id"].tolist()
    models["weak"]["customers"] = calm
    models["weak"]["tuning"] = predictions(labels["tuning"], right=0.3)

    result = head_to_head(
        models, labels, "customers", ("ours", MOST_LIKELY), ("weak", CATCH_COMPLAINTS)
    )

    assert result["first"]["rule"] == MOST_LIKELY
    assert result["other"]["rule"] == CATCH_COMPLAINTS
    assert result["other"]["negative_recall"] == 1.0  # it would be 0 with its most likely label
    assert result["first_minus_other"] == pytest.approx(
        result["first"]["macro_f1"] - result["other"]["macro_f1"]
    )
    low, high = result["first_minus_other_95ci"]
    assert low <= result["first_minus_other"] <= high


def test_the_planned_comparisons_use_models_that_will_be_scored():
    known = {*FINE_TUNED, *LLM_VALIDATION, *TFIDF_FILES, "camelbert-ready-made", SERVED}

    for _, *sides in HEADLINES:
        assert {model for model, _ in sides} <= known
