import numpy as np
import pandas as pd
import pytest

from acv.evaluate import LABELS, complaint_scores
from acv.tuning import score_candidate, threshold_without_peeking


def probabilities(negative):
    """The rest of the probability goes to neutral."""
    negative = np.asarray(negative, dtype=float)
    return np.column_stack([negative, 1 - negative, np.zeros(len(negative))])


def test_complaint_scores_come_from_the_confusion_matrix():
    matrix = [[8, 2, 0], [1, 5, 0], [3, 0, 4]]

    assert complaint_scores(matrix) == {
        "negative_recall": 8 / 10,
        "negative_precision": 8 / 12,
    }


def test_complaint_scores_are_zero_when_nothing_is_called_negative():
    assert complaint_scores([[0, 2, 0], [0, 5, 0], [0, 0, 4]]) == {
        "negative_recall": 0,
        "negative_precision": 0,
    }


def test_a_message_never_helps_to_choose_the_threshold_it_is_judged_by():
    """One complaint scores far below the rest. A threshold that saw it could catch it."""
    labels = ["negative"] * 10 + ["neutral"] * 10
    scores = [0.02] + [0.6] * 9 + [0.01] * 10

    answers = threshold_without_peeking(probabilities(scores), labels, recall=1.0)

    assert answers[0] == "neutral"
    assert answers[10:] == ["neutral"] * 10


def test_a_candidate_is_scored_with_and_without_a_threshold():
    labels = pd.DataFrame(
        {"id": [f"m{i}" for i in range(30)], "label": ["negative", "neutral", "positive"] * 10}
    )
    rows = pd.DataFrame(probabilities([0.3, 0.1, 0.1] * 10), columns=LABELS).assign(id=labels["id"])
    shuffled = rows.sample(frac=1, random_state=0)

    plain, tuned = score_candidate(shuffled, labels)

    assert (plain["rule"], plain["negative_recall"]) == ("most likely", 0)
    assert (tuned["rule"], tuned["negative_recall"]) == ("80% of customer complaints", 1)
    assert tuned["negative_threshold"] == pytest.approx(0.3, rel=0.01)
