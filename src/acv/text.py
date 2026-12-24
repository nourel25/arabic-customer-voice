"""Text cleaning shared by training and serving.

The API must clean a message exactly the way training did, otherwise the model
sees text it never learned from. That is why there is one function for both.
"""

import html
import re

BROKEN_EMOJI = re.compile(r"U(0001[0-9A-Fa-f]{4})")
RETWEET_PREFIX = re.compile(r"^\s*RT\s+@?\w+:\s*")
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
TATWEEL_AND_DIACRITICS = re.compile(r"[\u0640\u064b-\u065f\u0670]")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
URL = re.compile(r"(?:https?://|www\.)\S+")
MENTION = re.compile(r"@\w+")
# Phones, national IDs and order numbers: nine or more digits that may be split
# by spaces or dashes, or six or more in a row. \d also matches Arabic digits.
LONG_NUMBER = re.compile(r"\+?\d(?:[ -]?\d){8,}|\d{6,}")
STRETCHED_LETTER = re.compile(r"([\u0621-\u064a])\1{2,}")

MASK_TOKENS = re.compile(r"\b(?:URL|USER|EMAIL|NUM)\b")
NOT_A_WORD = re.compile(r"[\W_]+")
SAME_LETTER = str.maketrans("إأآىة", "ااايه")


def clean_text(text: str) -> str:
    """Mask personal data and remove noise, keeping emoji and punctuation."""
    text = html.unescape(str(text))
    text = BROKEN_EMOJI.sub(lambda match: chr(int(match.group(1), 16)), text)
    text = RETWEET_PREFIX.sub("", text)
    text = INVISIBLE.sub("", text)
    text = TATWEEL_AND_DIACRITICS.sub("", text)
    text = EMAIL.sub(" EMAIL ", text)
    text = URL.sub(" URL ", text)
    text = MENTION.sub(" USER ", text)
    text = LONG_NUMBER.sub(" NUM ", text)
    text = text.replace("#", " ").replace("_", " ")
    text = STRETCHED_LETTER.sub(r"\1\1", text)
    return " ".join(text.split())


def dedup_key(text: str) -> str:
    """Reduce a message to its words, so trivial variants compare equal."""
    key = MASK_TOKENS.sub(" ", clean_text(text))
    return NOT_A_WORD.sub(" ", key).strip().translate(SAME_LETTER)
