import datetime as dt
import json

import pytest

from acv.prediction_log import PredictionLog, read_log
from acv.predictor import Answer

NOW = dt.datetime(2026, 12, 24, 9, 30, tzinfo=dt.UTC)


def answer(label="negative", confidence=0.9):
    return Answer(label, confidence, {"negative": 0.9, "neutral": 0.05, "positive": 0.05}, 1.25)


def test_personal_data_is_masked_before_it_is_written(tmp_path):
    log = PredictionLog(tmp_path)

    log.write(["@ahmad_99 رقمي 0501234567 وايميلي a.b@mail.com"], [answer()], "m1", NOW)

    [file] = tmp_path.iterdir()
    content = file.read_text(encoding="utf-8")
    for secret in ("ahmad", "0501234567", "mail.com"):
        assert secret not in content
    assert "USER رقمي NUM وايميلي EMAIL" in content


def test_what_was_written_can_be_read_back_in_order(tmp_path):
    log = PredictionLog(tmp_path)
    log.write(["الأولى"], [answer()], "m1", NOW + dt.timedelta(days=1))
    log.write(["التانية", "التالتة"], [answer(), answer("neutral", 0.5)], "m1", NOW)

    rows = read_log(tmp_path)

    assert [row["text"] for row in rows] == ["التانية", "التالتة", "الأولى"]
    assert rows[1] == {
        "time": "2026-12-24T09:30:00+00:00",
        "model_version": "m1",
        "text": "التالتة",
        "label": "neutral",
        "confidence": 0.5,
        "pieces_per_word": 1.25,
    }


def test_old_days_are_deleted_and_other_files_are_left_alone(tmp_path):
    log = PredictionLog(tmp_path, keep_days=30)
    log.write(["قديمة"], [answer()], "m1", NOW - dt.timedelta(days=31))
    log.write(["على الحد"], [answer()], "m1", NOW - dt.timedelta(days=30))
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")

    log.write(["جديدة"], [answer()], "m1", NOW)

    assert [row["text"] for row in read_log(tmp_path)] == ["على الحد", "جديدة"]
    assert (tmp_path / "notes.txt").exists()


def test_a_half_written_last_line_does_not_lose_the_rest(tmp_path):
    log = PredictionLog(tmp_path)
    log.write(["كاملة"], [answer()], "m1", NOW)
    [file] = tmp_path.iterdir()
    with file.open("a", encoding="utf-8") as handle:
        handle.write('{"time": "2026-')

    assert [row["text"] for row in read_log(tmp_path)] == ["كاملة"]


def test_a_broken_line_in_the_middle_is_an_error(tmp_path):
    good = json.dumps({"time": "2026-12-24T09:30:00+00:00"})
    (tmp_path / "2026-12-24.jsonl").write_text(f"{good}\nbroken\n{good}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="2026-12-24.jsonl.*2"):
        read_log(tmp_path)
