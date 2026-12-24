import pandas as pd
import pytest

from acv.customer_data import (
    REVIEW,
    agreed_labels,
    build_customer_data,
    choose_tweets,
    in_bank_style,
    is_clear_praise,
    mix_writing_styles,
    reviewed_messages,
)
from acv.text import dedup_key


def rows(*items):
    return pd.DataFrame(items, columns=["text", "label", "source"])


def test_messages_are_cleaned_and_keep_their_label_and_source():
    data, _ = build_customer_data(
        rows(("@stc النت مقطوع من يومين يا شركة", "negative", "aracust")), keep_out=[]
    )

    assert data[["text", "label", "source"]].to_dict("records") == [
        {"text": "USER النت مقطوع من يومين يا شركة", "label": "negative", "source": "aracust"}
    ]


def test_repeated_messages_are_kept_once_and_disagreements_are_dropped():
    data, report = build_customer_data(
        rows(
            ("شكرا على سرعة الرد", "positive", "banks"),
            ("شكراً على سرعه الرد!", "positive", "aracust"),
            ("وصلني الرد منكم اليوم", "positive", "banks"),
            ("وصلني الرد منكم اليوم", "negative", "aracust"),
        ),
        keep_out=[],
    )

    assert data["text"].map(dedup_key).tolist() == [dedup_key("شكرا على سرعة الرد")]
    assert (report["dropped_duplicate"], report["dropped_conflicting_labels"]) == (1, 2)


def test_a_label_from_a_review_wins_over_the_same_message_elsewhere():
    data, _ = build_customer_data(
        rows(
            ("الطلب وصل متأخر جدا", "neutral", "aracust"),
            ("الطلب وصل متأخر جدا", "negative", REVIEW),
        ),
        keep_out=[],
    )

    assert data[["label", "source"]].values.tolist() == [["negative", REVIEW]]


def test_a_reviewed_message_is_kept_even_in_latin_letters():
    """They are the reason for the review: the model has never seen this writing."""
    franco = "el order lessa mawaslsh"

    data, _ = build_customer_data(
        rows((franco, "negative", REVIEW), (franco + " khales", "negative", "aracust")),
        keep_out=[],
    )

    assert data["text"].tolist() == [franco]


def test_review_labels_kept_for_testing_stay_out_of_training(tmp_path):
    file = tmp_path / "reviewed.parquet"
    pd.DataFrame(
        {
            "text": ["الطلب ضاع من شهر", "التطبيق واقف خالص"],
            "label": ["negative", "negative"],
            "use": ["train", "test"],
        }
    ).to_parquet(file)

    training, keep_out = reviewed_messages(file)

    assert training.values.tolist() == [["الطلب ضاع من شهر", "negative", REVIEW]]
    assert keep_out == ["التطبيق واقف خالص"]


def test_there_may_be_no_review_yet(tmp_path):
    training, keep_out = reviewed_messages(tmp_path / "missing.parquet")

    assert (len(training), keep_out) == (0, [])


def test_messages_from_the_company_and_too_short_ones_are_dropped():
    data, report = build_customer_data(
        rows(
            ("عميلنا العزيز نعتذر عن التأخير", "negative", "banks"),
            ("شكرا", "positive", "banks"),
        ),
        keep_out=[],
    )

    assert len(data) == 0
    assert (report["dropped_company_reply"], report["dropped_unusable"]) == (1, 1)


def test_nothing_close_to_an_evaluation_message_is_kept():
    words = "حولت المبلغ من البنك امس ولم يصل الى حسابي حتى الان ارجو"
    data, report = build_customer_data(
        rows(
            (f"{words} الرد", "negative", "banks"),
            (f"{words} المساعدة", "negative", "banks"),
            ("التطبيق ما يفتح معي من امس", "negative", "banks"),
        ),
        keep_out=[f"{words} الرد"],
    )

    assert data["text"].tolist() == ["التطبيق ما يفتح معي من امس"]
    assert report["dropped_near_evaluation"] == 2


def test_no_source_can_take_over_a_label_and_the_choice_is_repeatable():
    many = rows(*[(f"مشكلة رقم {i} في التطبيق", "negative", "banks") for i in range(50)])
    few = rows(*[(f"شكرا لكم مرة {i} جديدة", "positive", "aracust") for i in range(5)])
    both = pd.concat([many, few])

    data, report = build_customer_data(both, keep_out=[], per_group=10)
    again, _ = build_customer_data(both.sample(frac=1, random_state=1), keep_out=[], per_group=10)

    assert data.groupby("source").size().to_dict() == {"aracust": 5, "banks": 10}
    assert report["dropped_over_limit"] == 40
    pd.testing.assert_frame_equal(data, again)


def test_tweets_for_the_llm_are_new_and_repeatable():
    tweets = [f"كيف اقدر اغير الطلب رقم {i} من الموقع" for i in range(30)]
    known = [tweets[3]]

    chosen = choose_tweets(tweets + [tweets[0]], keep_out=known, count=20)

    assert len(chosen) == chosen["id"].nunique() == 20
    assert tweets[3] not in chosen["text"].tolist()
    pd.testing.assert_frame_equal(chosen, choose_tweets(tweets[::-1], keep_out=known, count=20))


def test_asking_for_more_tweets_than_there_are_is_an_error():
    with pytest.raises(ValueError, match="1"):
        choose_tweets(["كيف اقدر اغير الطلب"], keep_out=[], count=5)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("تطبيق ممتاز وسهل", True),
        ("شكراً لكم خدمة رائعة", True),
        ("موقع يحرم زبائنه", False),
        ("ممتاز بس الطلب يتأخر", False),
        ("جيد ولكن التوصيل غالي", False),
        ("مش حلو خالص", False),
    ],
)
def test_only_plain_praise_counts_as_a_good_review(text, expected):
    assert is_clear_praise(text) is expected


def test_a_tweet_is_used_only_when_both_llms_give_the_same_label():
    tweets = pd.DataFrame({"id": ["a", "b", "c"], "text": ["نص اول", "نص ثاني", "نص ثالث"]})
    columns = ["id", "negative", "neutral", "positive"]
    first = pd.DataFrame(
        [("a", 0.5, 0.1, 0.0), ("b", 0.6, 0.3, 0.1), ("c", 0, 0, 1)], columns=columns
    )
    second = pd.DataFrame(
        [("c", 0.1, 0.1, 0.4), ("b", 0.2, 0.7, 0.1), ("a", 0.9, 0, 0)], columns=columns
    )

    data = agreed_labels(tweets, [first, second])

    assert data.to_dict("records") == [
        {"id": "a", "text": "نص اول", "label": "negative", "source": "llm"},
        {"id": "c", "text": "نص ثالث", "label": "positive", "source": "llm"},
    ]


def test_a_tweet_without_an_answer_is_an_error():
    tweets = pd.DataFrame({"id": ["a", "b"], "text": ["نص اول", "نص ثاني"]})
    only_a = pd.DataFrame({"id": ["a"], "negative": [1.0], "neutral": [0.0], "positive": [0.0]})

    with pytest.raises(KeyError):
        agreed_labels(tweets, [only_a])


def test_bank_style_writes_letters_and_marks_like_the_banks_file():
    assert (
        in_bank_style("USER أهلا، خدمة سيئة إلى متى؟ 😡 (رقم ٥) URL")
        == "اهلا خدمه سيءه الي متي؟ رقم 5"
    )


def test_half_of_the_messages_are_written_in_the_bank_style():
    texts = [f"الخدمة رقم {i} سيئة، متى الحل؟" for i in range(200)]
    data = pd.DataFrame({"text": texts, "label": "negative"})

    mixed = mix_writing_styles(data)

    changed = mixed["text"] != data["text"]
    assert 70 < changed.sum() < 130
    assert (mixed.loc[changed, "text"] == data.loc[changed, "text"].map(in_bank_style)).all()
    assert mixed["label"].equals(data["label"])
    pd.testing.assert_frame_equal(mixed, mix_writing_styles(data))
