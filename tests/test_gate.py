import json

import pytest

from acv.gate import FLOORS, check, main

SERVED = {"customer_macro_f1": 0.842, "customer_negative_recall": 0.895, "asad_macro_f1": 0.786}


def test_the_floors_are_the_ones_agreed_before_the_test_was_opened():
    assert FLOORS == {
        "customer_macro_f1": 0.81,
        "customer_negative_recall": 0.80,
        "asad_macro_f1": 0.776,
    }


def test_the_served_model_passes():
    assert check(SERVED) == []


@pytest.mark.parametrize("metric", FLOORS)
def test_one_low_number_is_enough_to_fail(metric):
    [problem] = check({**SERVED, metric: FLOORS[metric] - 0.001})

    assert metric in problem


def test_a_missing_number_fails_instead_of_passing_silently():
    [problem] = check({"customer_macro_f1": 0.9, "asad_macro_f1": 0.9})

    assert "customer_negative_recall" in problem


def write_reports(folder, asad_right):
    """Two reports as training and tuning write them. Scores are recomputed from the counts."""
    wrong = 100 - asad_right
    asad = [[asad_right, wrong, 0], [wrong, asad_right, 0], [0, 0, 100]]
    customers = [[51, 5, 1], [4, 14, 1], [1, 1, 19]]
    (folder / "training").mkdir()
    (folder / "training" / "m.json").write_text(
        json.dumps({"confusion_matrix": asad, "macro_f1": 0.99}), "utf-8"
    )
    row = {"model": "m", "rule": "most likely", "confusion_matrix": customers, "macro_f1": 0.99}
    (folder / "tuning").mkdir()
    (folder / "tuning" / "results.json").write_text(json.dumps([row]), "utf-8")
    (folder / "served.json").write_text(json.dumps({"run": "m", "rule": "most likely"}), "utf-8")


@pytest.mark.parametrize(("asad_right", "code"), [(90, 0), (40, 1)])
def test_command_fails_the_build_when_the_model_is_weak(tmp_path, capsys, asad_right, code):
    write_reports(tmp_path, asad_right)

    assert main([str(tmp_path / "served.json"), "--reports", str(tmp_path)]) == code

    printed = capsys.readouterr().out
    assert "0.990" not in printed  # a hand-written score is never trusted
    assert ("FAILED" in printed) == bool(code)
