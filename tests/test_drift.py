import numpy as np
import pytest

from acv.drift import compare, psi


def rows(count, label=("negative", "neutral", "positive"), confidence=0.9, pieces=1.2, words=6):
    rng = np.random.default_rng(count)
    return [
        {
            "text": "كلمة " * int(rng.integers(words - 2, words + 3)),
            "label": str(rng.choice(label)),
            "confidence": float(np.clip(rng.normal(confidence, 0.05), 0, 1)),
            "pieces_per_word": float(rng.normal(pieces, 0.1)),
        }
        for _ in range(count)
    ]


def by_name(results):
    return {result["feature"]: result for result in results}


def test_psi_matches_a_hand_calculation():
    # (0.5-0.25)*ln(0.5/0.25) + (0.5-0.75)*ln(0.5/0.75)
    assert psi(np.array([5000, 5000]), np.array([2500, 7500])) == pytest.approx(0.2747, abs=0.001)


def test_psi_of_an_empty_group_is_large_but_finite():
    value = psi(np.array([100, 0]), np.array([0, 100]))

    assert 1 < value < 100


def test_the_same_kind_of_messages_is_stable():
    results = compare(rows(1000), rows(900))

    assert {result["status"] for result in results} == {"stable"}


def test_each_kind_of_change_shows_in_its_own_feature():
    normal = rows(1000)

    assert by_name(compare(normal, rows(900, pieces=3)))["pieces_per_word"]["status"] == "changed"
    assert by_name(compare(normal, rows(900, words=40)))["characters"]["status"] == "changed"
    assert by_name(compare(normal, rows(900, confidence=0.5)))["confidence"]["status"] == "changed"
    only_neutral = by_name(compare(normal, rows(900, label=("neutral",))))
    assert only_neutral["label"]["status"] == "changed"
    assert only_neutral["characters"]["status"] == "stable"


def test_too_few_messages_give_no_verdict():
    with pytest.raises(ValueError, match="200"):
        compare(rows(1000), rows(50))
