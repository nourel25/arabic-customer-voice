import openpyxl
import pandas as pd
import pytest

from acv.labeling import FIRST_ROW, write_sheet
from acv.review import choose_for_review, describe, estimate_quality, save_reviewed


def row(text, confidence=0.95, pieces=1.2, label="neutral", model="m1"):
    return {
        "time": "2026-12-24T09:30:00+00:00",
        "model_version": model,
        "text": text,
        "label": label,
        "confidence": confidence,
        "pieces_per_word": pieces,
    }


WORDS = "تفاح برتقال موز عنب تين رمان خوخ مشمش كرز توت بطيخ شمام ليمون جوافة مانجو".split()


def sure(count):
    return [row(f"{WORDS[i % 15]} {WORDS[i // 15]} كلام عادي") for i in range(count)]


def test_unsure_and_unfamiliar_messages_are_chosen():
    rows = [*sure(50), row("مش متأكد منها", confidence=0.4), row("el order fen", pieces=3.0)]

    chosen = choose_for_review(rows, count=10)

    reasons = dict(zip(chosen["text"], chosen["reason"], strict=True))
    assert reasons["مش متأكد منها"] == "unsure"
    assert reasons["el order fen"] == "unfamiliar"


def test_some_sure_messages_are_always_included():
    """Without them, a model that is sure and wrong would never be found out."""
    rows = [*sure(100), *[row(f"{a} {b} غريبة", confidence=0.3) for a in WORDS for b in WORDS]]

    chosen = choose_for_review(rows, count=50)

    assert len(chosen) == 50
    assert (chosen["reason"] == "random").sum() == 25


def test_the_same_message_is_reviewed_once():
    rows = [row("نفس الرسالة", confidence=0.3), row("نفس الرسالة!!", confidence=0.4), *sure(20)]

    chosen = choose_for_review(rows, count=20)

    assert chosen["text"].str.startswith("نفس الرسالة").sum() == 1


def test_messages_that_were_reviewed_before_are_not_chosen_again():
    rows = [row("اتراجعت قبل كده", confidence=0.3), *sure(20)]

    chosen = choose_for_review(rows, count=20, known=["اتراجعت قبل كده"])

    assert "اتراجعت قبل كده" not in set(chosen["text"])


def test_accuracy_is_weighted_by_how_common_each_kind_of_message_is():
    """The review file holds mostly hard messages, so a plain average would look too bad."""
    easy = sure(90)
    hard = [row(f"{word} غريبة", confidence=0.4) for word in WORDS[:10]]
    texts = [*[r["text"] for r in easy[:4]], *[r["text"] for r in hard[:4]]]
    # The model said neutral every time: right for all 4 easy ones and for 1 of 4 hard ones.
    labels = ["neutral"] * 5 + ["negative"] * 3
    reviewed = pd.DataFrame({"text": texts, "label": labels})

    result = estimate_quality(reviewed, [*easy, *hard])

    assert result["by_kind"] == {"random": (4, 1.0), "unsure": (4, 0.25)}
    assert result["accuracy"] == pytest.approx(0.9 * 1.0 + 0.1 * 0.25)
    assert (result["messages"], result["complaints"]) == (8, 3)
    assert result["complaint_recall"] == 0


def test_complaints_caught_are_weighted_too():
    easy = [row(f"{word} عادي", label="negative") for word in WORDS[:9]]
    hard = [row("غريبة جدا", confidence=0.4, label="neutral")]
    texts = [easy[0]["text"], easy[1]["text"], hard[0]["text"]]
    reviewed = pd.DataFrame({"text": texts, "label": ["negative", "neutral", "negative"]})

    result = estimate_quality(reviewed, [*easy, *hard])

    # Easy: 90% of the log, half are complaints and all of those were caught.
    # Hard: 10% of the log, all are complaints and none was caught.
    assert result["complaint_recall"] == pytest.approx(0.45 / 0.55)


def test_only_the_model_that_runs_now_is_judged():
    old = [row(f"{word} قديم", model="m1") for word in WORDS]
    new = [row(f"{word} جديد", model="m2") for word in WORDS]
    texts = [old[0]["text"], new[0]["text"]]
    reviewed = pd.DataFrame({"text": texts, "label": ["negative", "neutral"]})

    result = estimate_quality(reviewed, [*old, *new])

    assert (result["messages"], result["accuracy"]) == (1, 1.0)
    assert set(choose_for_review([*old, *new], count=30)["text"]) == {r["text"] for r in new}


def test_no_estimate_when_a_kind_of_message_was_never_reviewed():
    rows = [*sure(50), row("مش متأكد", confidence=0.4)]
    reviewed = pd.DataFrame({"text": [rows[0]["text"]], "label": ["neutral"]})

    result = estimate_quality(reviewed, rows)

    assert result["accuracy"] is None
    assert result["complaint_recall"] is None


@pytest.mark.parametrize(
    ("messages", "accuracy", "complaints", "recall", "verdict"),
    [
        (199, 0.50, 90, 0.50, "Too early"),
        (200, 0.74, 90, 0.90, "Train again: accuracy"),
        (200, 0.75, 49, 0.10, "Accuracy is fine"),
        (200, 0.75, 50, 0.69, "Train again: fewer"),
        (200, 0.75, 50, 0.70, "No need"),
    ],
)
def test_when_to_train_again(messages, accuracy, complaints, recall, verdict):
    quality = {
        "messages": messages,
        "complaints": complaints,
        "by_kind": {"random": (messages, accuracy)},
        "accuracy": accuracy,
        "complaint_recall": recall,
    }

    assert describe(quality).splitlines()[-1].startswith(verdict)


@pytest.fixture
def answered(tmp_path):
    messages = pd.DataFrame(
        {"number": [1, 2, 3], "text": ["الطلب ضاع", "مش مفهومة", "رسالة من الاختبار النهائي"]}
    )
    sheet = tmp_path / "review.xlsx"
    write_sheet(messages, sheet)
    book = openpyxl.load_workbook(sheet)
    for offset, digit in enumerate((1, 4, 2)):
        book.worksheets[0].cell(FIRST_ROW + offset, 3).value = digit
    book.save(sheet)
    return sheet


def test_corrected_labels_are_added_for_the_next_training(answered, tmp_path):
    target = tmp_path / "reviewed.parquet"
    old = {"id": ["r-old"], "text": ["قديمة"], "label": ["neutral"], "use": ["train"]}
    pd.DataFrame(old).to_parquet(target)

    save_reviewed(answered, target, keep_out=[])
    result = save_reviewed(answered, target, keep_out=[])  # doing it twice changes nothing

    assert result["text"].tolist() == ["قديمة", "الطلب ضاع", "رسالة من الاختبار النهائي"]
    assert result["label"].tolist() == ["neutral", "negative", "neutral"]
    assert result["id"].is_unique
    pd.testing.assert_frame_equal(pd.read_parquet(target), result)


def test_some_labels_are_kept_to_judge_the_next_model(tmp_path):
    messages = pd.DataFrame({"number": range(1, 201), "text": [r["text"] for r in sure(200)]})
    sheet = tmp_path / "review.xlsx"
    write_sheet(messages, sheet)
    book = openpyxl.load_workbook(sheet)
    for offset in range(200):
        book.worksheets[0].cell(FIRST_ROW + offset, 3).value = 2
    book.save(sheet)

    result = save_reviewed(sheet, tmp_path / "reviewed.parquet", keep_out=[])
    again = save_reviewed(sheet, tmp_path / "other.parquet", keep_out=[])

    assert 0.2 < (result["use"] == "test").mean() < 0.4
    assert set(result["use"]) == {"train", "test"}
    assert again["use"].tolist() == result["use"].tolist()


def test_a_message_from_a_test_never_enters_the_training_data(answered, tmp_path):
    result = save_reviewed(
        answered, tmp_path / "reviewed.parquet", keep_out=["رسالة من الاختبار النهائي!"]
    )

    assert result["text"].tolist() == ["الطلب ضاع"]
