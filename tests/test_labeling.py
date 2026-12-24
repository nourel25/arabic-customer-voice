import openpyxl
import pandas as pd
import pytest

from acv.labeling import DIALECT, read_sheet, write_sheet


@pytest.fixture
def messages():
    texts = ["وين طلبي؟", "=1+1 خدمة", "شكرا\x08 لكم", "كم السعر"]
    return pd.DataFrame({"number": [1, 2, 3, 4], "text": texts, "rating": [1, -1, 0, 1]})


def fill(path, answers):
    """Type answers the way a person would, by message number."""
    book = openpyxl.load_workbook(path)
    sheet = book.worksheets[0]
    for row in sheet.iter_rows(min_row=3):
        row[2].value = answers.get(row[0].value)
    book.save(path)


def test_answers_come_back_as_labels_and_unclear_messages_are_left_out(messages, tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path)
    fill(path, {1: 1, 2: 4, 3: 3, 4: 2})

    labels = read_sheet(path)

    assert labels.to_dict("records") == [
        {"number": 1, "label": "negative"},
        {"number": 3, "label": "positive"},
        {"number": 4, "label": "neutral"},
    ]


def test_dialect_has_its_own_answers_and_keeps_the_fourth_one(messages, tmp_path):
    """Without it, a model would have to call a Levantine message Egyptian, Gulf or MSA."""
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path, DIALECT)
    fill(path, {1: 2, 2: 4, 3: 3, 4: 1})

    assert read_sheet(path, DIALECT)["label"].tolist() == ["gulf", "other", "msa", "egyptian"]
    shown = openpyxl.load_workbook(path).worksheets[0]["B1"].value
    assert "خليجي" in shown
    assert "سلبي" not in shown


def test_labelling_can_stop_early(messages, tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path)
    fill(path, {1: 1, 2: 3})

    assert read_sheet(path)["number"].tolist() == [1, 2]


def test_skipped_message_is_reported_because_it_may_be_a_hard_one(messages, tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path)
    fill(path, {1: 1, 3: 2})

    with pytest.raises(ValueError, match=r"\[2\]"):
        read_sheet(path)


def test_empty_sheet_is_not_a_finished_one(messages, tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path)

    with pytest.raises(ValueError, match="no answers"):
        read_sheet(path)


def test_wrong_answer_is_rejected(messages, tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path)
    fill(path, {1: 1, 2: 7, 3: 2, 4: 2})

    with pytest.raises(ValueError, match=r"\[2\]"):
        read_sheet(path)


def test_finished_work_is_never_overwritten(messages, tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path)
    fill(path, {1: 1})

    with pytest.raises(FileExistsError):
        write_sheet(messages, path)


def test_message_that_looks_like_a_formula_stays_text(messages, tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path)

    cell = openpyxl.load_workbook(path).worksheets[0]["B4"]
    assert (cell.value, cell.data_type) == ("=1+1 خدمة", "s")


def test_sheet_does_not_show_anything_that_could_influence_the_answer(messages, tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(messages, path)

    sheet = openpyxl.load_workbook(path).worksheets[0]
    assert sheet.max_column == 4  # number, message, answer, and the answer in words
    assert all(row[2].value is None for row in sheet.iter_rows(min_row=3))
