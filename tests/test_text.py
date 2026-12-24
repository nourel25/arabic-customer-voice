import pytest

from acv.text import clean_text, dedup_key


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("رقمي 0501234567 كلموني", "رقمي NUM كلموني"),
        ("رقمي ٠٥٠١٢٣٤٥٦٧", "رقمي NUM"),
        ("جوالي 050 123 4567", "جوالي NUM"),
        ("جوالي +966-50-123-4567", "جوالي NUM"),
        ("بلاغ رقم SD12345678 متأخر", "بلاغ رقم SD NUM متأخر"),
        ("@STCcare_KSA النت بطيء", "USER النت بطيء"),
        ("راسلني someone.x@example.com", "راسلني EMAIL"),
        ("شوف https://t.co/abc123XYZ الرد", "شوف URL الرد"),
        ("RT KAUST_NewsAR: خبر جديد", "خبر جديد"),
    ],
)
def test_personal_data_is_masked(raw, expected):
    assert clean_text(raw) == expected


@pytest.mark.parametrize("raw", ["الطلب تأخر 15 يوم", "السعر 2500 ريال", "موسم 2019-2020"])
def test_short_numbers_survive_because_they_carry_meaning(raw):
    assert clean_text(raw) == raw


def test_broken_emoji_codes_become_real_emoji():
    assert clean_text("خدمة سيئةU0001f92c") == "خدمة سيئة🤬"


def test_emoji_are_kept_because_they_carry_sentiment():
    assert clean_text("شكرا لكم ❤😍") == "شكرا لكم ❤😍"


def test_hashtag_words_are_kept_as_text():
    assert clean_text("#خدمة_العملاء ممتازة") == "خدمة العملاء ممتازة"


def test_visual_noise_is_removed():
    assert clean_text("خــدمة  رائِعَةٌ\u200f &lt3\n جداااااا") == "خدمة رائعة <3 جداا"


def test_cleaning_twice_changes_nothing():
    once = clean_text("RT @a: #شكوى_عاجلة 0501234567 https://t.co/x جدااااا &gt&gt U0001f92c")

    assert clean_text(once) == once


@pytest.mark.parametrize("raw", ["", "   ", "\u200f"])
def test_blank_input_gives_an_empty_string(raw):
    assert clean_text(raw) == ""


def test_dedup_key_ignores_differences_that_do_not_change_the_message():
    a = "@noon الطلبيّة لم تصل إلى الآن!! https://t.co/1"
    b = "الطلبية لم تصل الي الان 😡"

    assert dedup_key(a) == dedup_key(b) != ""


def test_dedup_key_keeps_different_messages_apart():
    assert dedup_key("الطلب وصل") != dedup_key("الطلب ما وصل")
