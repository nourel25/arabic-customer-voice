import hashlib

import pandas as pd
import pytest

from acv import data as data_module
from acv.data import (
    assign_split,
    build_dataset,
    dataset_version,
    fetch,
    load_split,
    near_duplicates,
)
from acv.text import dedup_key


def raw(*rows):
    return pd.DataFrame(rows, columns=["id", "text", "label"])


def test_repeated_message_is_kept_once():
    data, report = build_dataset(
        raw(("1", "الطلب تأخر", "negative"), ("2", "@noon الطلب تأخر!!", "negative")), []
    )

    assert list(data["id"]) == ["1"]
    assert report["dropped_duplicate"] == 1


def test_message_with_contradicting_labels_is_dropped_completely():
    data, report = build_dataset(
        raw(
            ("1", "الله كريم", "positive"), ("2", "الله كريم", "neutral"), ("3", "شكرا", "positive")
        ),
        [],
    )

    assert list(data["id"]) == ["3"]
    assert report["dropped_conflicting_labels"] == 2


def test_message_that_appears_in_the_official_test_is_dropped():
    data, report = build_dataset(
        raw(("1", "صباح الخير", "neutral"), ("2", "شكرا لكم", "positive")), ["@x صباح الخير 🌹"]
    )

    assert list(data["id"]) == ["2"]
    assert report["dropped_in_official_test"] == 1


def test_message_with_no_words_is_dropped():
    data, report = build_dataset(raw(("1", "@noon", "neutral"), ("2", "شكرا", "positive")), [])

    assert list(data["id"]) == ["2"]
    assert report["dropped_no_words"] == 1


SPAM = "ادعموا جمعية الحي الخيرية اليوم وشاركوا الرابط مع كل الاهل والاصدقاء الان نسخة"


def spam_in_split(split):
    """A copy of the spam message whose changing last word lands it in the given split."""
    return next(t for i in range(500) if assign_split(dedup_key(t := f"{SPAM} {i}")) == split)


def test_near_duplicates_finds_a_message_with_one_changed_word():
    found = near_duplicates([f"{SPAM} 5", "الطلب وصل"], [f"{SPAM} x", "الطلب ما وصل"])

    assert found.tolist() == [True, False]


@pytest.mark.parametrize("evaluation_split", ["validation", "test"])
def test_training_copy_of_an_evaluation_message_is_dropped(evaluation_split):
    held_out, training = spam_in_split(evaluation_split), spam_in_split("train")

    data, report = build_dataset(
        raw(("held out", held_out, "neutral"), ("training", training, "neutral")), []
    )

    assert list(data["id"]) == ["held out"]
    assert report["dropped_near_evaluation"] == 1


def test_training_copy_of_an_official_test_message_is_dropped():
    data, report = build_dataset(raw(("1", spam_in_split("train"), "neutral")), [f"{SPAM} x"])

    assert len(data) == 0
    assert report["dropped_near_evaluation"] == 1


def test_report_accounts_for_every_input_row():
    rows = [(str(i), f"رسالة رقم {i % 7}", "neutral") for i in range(20)]

    data, report = build_dataset(raw(*rows), ["رسالة رقم 3"])

    dropped = sum(n for name, n in report.items() if name.startswith("dropped_"))
    assert report["input_rows"] == 20 == len(data) + dropped


def test_saved_text_has_personal_data_masked():
    data, _ = build_dataset(raw(("1", "كلموني 0501234567", "neutral")), [])

    assert data["text"].iloc[0] == "كلموني NUM"


def test_unexpected_label_stops_the_build():
    with pytest.raises(ValueError, match="mixed"):
        build_dataset(raw(("1", "نص", "mixed")), [])


def test_split_is_about_80_10_10():
    share = pd.Series([assign_split(f"message {i}") for i in range(20_000)]).value_counts(
        normalize=True
    )

    assert share["train"] == pytest.approx(0.8, abs=0.02)
    assert share["validation"] == pytest.approx(0.1, abs=0.02)
    assert share["test"] == pytest.approx(0.1, abs=0.02)


def test_adding_data_never_moves_a_message_to_another_split():
    first = [(str(i), f"رسالة عن الموضوع {i}", "neutral") for i in range(50)]
    extra = [(str(i), f"رسالة عن الموضوع {i}", "neutral") for i in range(50, 120)]

    before, _ = build_dataset(raw(*first), [])
    after, _ = build_dataset(raw(*extra, *first), [])

    merged = before.merge(after, on="id", suffixes=("_before", "_after"))
    assert len(merged) == 50
    assert (merged["split_before"] == merged["split_after"]).all()


def test_version_changes_when_a_label_changes_but_not_with_row_order():
    rows = [("1", "الطلب تأخر", "negative"), ("2", "شكرا لكم", "positive")]
    data, _ = build_dataset(raw(*rows), [])
    reordered, _ = build_dataset(raw(*rows[::-1]), [])
    relabelled, _ = build_dataset(raw(("1", "الطلب تأخر", "neutral"), rows[1]), [])

    assert dataset_version(data) == dataset_version(reordered)
    assert dataset_version(data) != dataset_version(relabelled)


def test_fetch_rejects_a_file_whose_checksum_changed(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(b"tampered")
    target = tmp_path / "raw" / "file.csv"

    with pytest.raises(ValueError, match="checksum"):
        fetch(source.as_uri(), hashlib.sha256(b"original").hexdigest(), target)

    assert not target.exists()


def test_fetch_saves_a_file_with_the_right_checksum(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(b"original")
    target = tmp_path / "raw" / "file.csv"

    fetch(source.as_uri(), hashlib.sha256(b"original").hexdigest(), target)

    assert target.read_bytes() == b"original"


def test_test_split_is_locked_until_final_evaluation(tmp_path):
    data, _ = build_dataset(raw(*[(str(i), f"رسالة {i}", "neutral") for i in range(200)]), [])
    path = tmp_path / "asad.parquet"
    data.to_parquet(path)

    with pytest.raises(PermissionError, match="final"):
        load_split("test", path)

    assert len(load_split("test", path, final_evaluation=True)) > 0
    assert set(load_split("validation", path)["split"]) == {"validation"}


@pytest.mark.parametrize("words", range(10, 101, 10))
def test_pair_exactly_on_the_limit_is_a_near_duplicate_whatever_the_rounding(words):
    message = [f"w{i}" for i in range(words)]
    changed = [*message[: words * 9 // 10], *(f"x{i}" for i in range(words // 10))]

    assert near_duplicates([" ".join(message)], [" ".join(changed)]).tolist() == [True]


def test_evaluation_texts_leave_out_the_training_split(tmp_path, monkeypatch):
    rows = [("تدريب", "train"), ("تحقق", "validation"), ("اختبار", "test")]
    pd.DataFrame(rows, columns=["text", "split"]).to_parquet(tmp_path / "asad.parquet")
    pd.DataFrame({"Text": ["رسمي", None]}).to_csv(tmp_path / "test1_with_text.csv", index=False)
    monkeypatch.setattr(data_module, "PROCESSED_FILE", tmp_path / "asad.parquet")
    monkeypatch.setattr(data_module, "RAW_DIR", tmp_path)

    assert data_module.evaluation_texts() == ["تحقق", "اختبار", "رسمي"]
