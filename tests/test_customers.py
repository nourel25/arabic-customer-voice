import openpyxl
import pandas as pd
import pytest

from acv.customers import choose_messages, save_labels, split_messages
from acv.labeling import write_sheet

COMPANIES = ["talbat", "swvl", "telecom_egypt", "Raya", "hilton"]
LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def words(number):
    """A different, valid message for every number."""
    letters = [LETTERS[number // 28**i % 28] for i in range(3)]
    return " ".join(f"{letter}{letter}كلمة{i}" for i, letter in enumerate(letters))


@pytest.fixture
def tweets():
    return [f"متى يفتح {words(i)}" for i in range(400)]


@pytest.fixture
def reviews():
    rows = [
        (f"التطبيق {words(1000 + i)}", rating, company)
        for i, (rating, company) in enumerate(
            [(r, c) for r in (-1, 0, 1) for c in COMPANIES for _ in range(40)]
        )
    ]
    return pd.DataFrame(rows, columns=["review_description", "rating", "company"])


def test_half_are_tweets_and_reviews_cover_every_company_and_rating(tweets, reviews):
    chosen = choose_messages(tweets, reviews, already_seen=[])

    assert len(chosen) == 400
    assert chosen["source"].value_counts().to_dict() == {"tweet": 200, "review": 200}
    from_reviews = chosen[chosen["source"] == "review"]
    assert from_reviews["rating"].value_counts().to_dict() == {1: 96, -1: 68, 0: 36}
    companies = from_reviews["company"].where(from_reviews["company"].isin(COMPANIES[:3]), "other")
    assert companies.value_counts().to_dict() == dict.fromkeys([*COMPANIES[:3], "other"], 50)


def test_same_messages_and_order_every_time_whatever_the_input_order(tweets, reviews):
    first = choose_messages(tweets, reviews, already_seen=[])
    second = choose_messages(tweets[::-1], reviews.sample(frac=1, random_state=5), already_seen=[])

    pd.testing.assert_frame_equal(first, second)
    assert first["number"].tolist() == list(range(1, 401))
    assert first["id"].is_unique
    # Mixed, so the person labelling cannot guess from the position.
    assert first["source"].head(40).nunique() == 2


def test_unusable_messages_are_never_chosen(tweets, reviews):
    trained_on = "متى يفتح فرع الدمام الجديد وهل فيه مواقف سيارات قريبة من المدخل"
    unusable = [
        trained_on,
        trained_on + " الرئيسي",  # one word away from a training message
        "شكرا لكم",  # too short
        "كلمة " * 51,  # too long
        "my salary is late please help",  # not Arabic
        "حياك الله عميلنا العزيز نفيدكم أن توثيق العقود عبر منصة قوى الزامي",
        "أهلا بك في مدد، نسعد بخدمتك دوما",
        "تم الرد على استفساركم وشكرا لتواصلكم مع قوى",
    ]

    # 196 good tweets are not enough for 200, so any unusable one would have to be used.
    with pytest.raises(ValueError, match="196"):
        choose_messages([*tweets[:196], *unusable], reviews, already_seen=[trained_on])


def test_customer_who_mentions_the_company_is_kept(tweets, reviews):
    customers = [
        "السلام عليكم عزيزي ابي اقدم على وظيفة",
        "شكرا لخدمتكم ولكن الطلب تأخر كثير",
        "نامل منكم توصيل مشكلتنا الى المدير",
        "ليه مايتم الرد على الرقم في الرابط",
    ]

    chosen = choose_messages([*tweets[:196], *customers], reviews, already_seen=[])

    assert set(customers) <= set(chosen["text"])


def test_repeated_messages_are_chosen_once(tweets, reviews):
    chosen = choose_messages([*tweets[:200], *(t + " !!" for t in tweets[:200])], reviews, [])

    assert chosen["text"].str.rstrip(" !").is_unique


def test_personal_data_is_masked(reviews):
    tweets = [f"رقمي 0551234567 متى يفتح {words(i)}" for i in range(200)]

    chosen = choose_messages(tweets, reviews, already_seen=[])

    assert not chosen["text"].str.contains("0551234567").any()
    assert chosen["text"].str.contains("NUM").sum() == 200


def test_saved_labels_match_the_messages_and_hold_no_text(tweets, reviews, tmp_path):
    messages = choose_messages(tweets, reviews, already_seen=[])
    write_sheet(messages, tmp_path / "sheet.xlsx")
    book = openpyxl.load_workbook(tmp_path / "sheet.xlsx")
    for number, answer in ((1, 3), (2, 4), (3, 1)):
        book.worksheets[0].cell(number + 2, 3, answer)
    book.save(tmp_path / "sheet.xlsx")

    save_labels(messages, tmp_path / "sheet.xlsx", tmp_path / "labels.csv")

    saved = pd.read_csv(tmp_path / "labels.csv")
    assert saved.to_dict("records") == [
        {"id": messages["id"][0], "label": "positive", "source": messages["source"][0]},
        {"id": messages["id"][2], "label": "negative", "source": messages["source"][2]},
    ]


def test_tuning_messages_and_test_messages_never_mix(tweets, reviews):
    messages = choose_messages(tweets, reviews, already_seen=[])

    test, tuning = split_messages(messages)

    assert test["number"].tolist() == list(range(1, 300))
    assert tuning["number"].tolist() == list(range(300, 401))
