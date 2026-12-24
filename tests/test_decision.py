import numpy as np
import pytest

from acv.decision import choose_negative_threshold, decide

NAMES = ["negative", "neutral", "positive"]


def just_below(score):
    return pytest.approx(score, rel=2e-3)


def test_threshold_is_the_highest_that_still_catches_the_wanted_share():
    negative_scores = [0.9, 0.6, 0.3, 0.2, 0.05, 0.99, 0.25]
    labels = ["negative"] * 5 + ["neutral", "positive"]

    assert choose_negative_threshold(negative_scores, labels, recall=0.8) == just_below(0.2)
    # 3.5 of 5 complaints is not possible, so it has to catch 4, never 3.
    assert choose_negative_threshold(negative_scores, labels, recall=0.7) == just_below(0.2)


def test_another_computer_rounding_differently_does_not_lose_the_last_complaint():
    scores = np.array([0.9, 0.12777316])
    threshold = choose_negative_threshold(scores, ["negative"] * 2, recall=1.0)

    assert (scores - 1e-6 >= threshold).all()


def test_threshold_does_not_ask_for_one_more_because_of_float_rounding():
    scores = np.arange(100, 0, -1) / 100  # 0.55 * 100 is 55.00000000000001 on a computer

    threshold = choose_negative_threshold(scores, ["negative"] * 100, recall=0.55)

    assert threshold == just_below(scores[54])


def test_threshold_needs_complaints_to_learn_from():
    with pytest.raises(ValueError, match="no negative"):
        choose_negative_threshold([0.1, 0.2], ["neutral", "positive"], recall=0.8)


def test_without_a_threshold_the_most_likely_label_wins():
    labels, confidence = decide(np.array([[0.2, 0.7, 0.1], [0.1, 0.3, 0.6]]), NAMES)

    assert labels == ["neutral", "positive"]
    assert confidence.tolist() == [0.7, 0.6]


def test_threshold_decides_negative_and_confidence_stays_the_real_probability():
    probabilities = np.array([[0.2, 0.7, 0.1], [0.19, 0.7, 0.11], [0.05, 0.35, 0.6]])

    labels, confidence = decide(probabilities, NAMES, negative_threshold=0.2)

    assert labels == ["negative", "neutral", "positive"]
    assert confidence.tolist() == [0.2, 0.7, 0.6]


def test_high_threshold_blocks_negative_even_when_it_is_the_most_likely():
    labels, confidence = decide(np.array([[0.4, 0.25, 0.35]]), NAMES, negative_threshold=0.5)

    assert (labels, confidence.tolist()) == (["positive"], [0.35])


def test_threshold_follows_the_label_name_not_its_position():
    names = ["positive", "negative", "neutral"]

    labels, _ = decide(np.array([[0.1, 0.3, 0.6]]), names, negative_threshold=0.3)

    assert labels == ["negative"]
