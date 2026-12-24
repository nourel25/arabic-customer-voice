"""Choose 400 real customer messages for a person to label, as a separate test.

ASAD is public tweets. This shows whether our model also works on customers.

Run with: python -m acv.customers choose
          python -m acv.customers save-labels
          python -m acv.customers choose-dialect   # the same messages, for the next task
"""

import argparse
import hashlib
import json
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from acv.data import RAW_DIR, fetch, load_split, near_duplicates
from acv.labeling import DIALECT, read_sheet, write_sheet
from acv.text import clean_text, dedup_key

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
# Saudi customers writing to customer care accounts (MIT licence).
TWEETS_URL = KAGGLE + "alshreefabdullh/saudi-customer-care-tweets/data.json?datasetVersionNumber=1"
TWEETS_SHA256 = "b034f569d26dc2b6317015f4c5068e889fa4d4a90feb6e20809362002513d753"
# Mostly Egyptian app reviews (CC BY-SA 4.0 licence).
REVIEWS_URL = KAGGLE + "fahdseddik/arabic-company-reviews/CompanyReviews.csv?datasetVersionNumber=1"
REVIEWS_SHA256 = "9a187c936f4980800d45cfd0da116195ced7b7c3ff10b536f0bd32e91e5c669e"

FOLDER = Path("data/customers")
SHEET_FILE = FOLDER / "to_label.xlsx"
DIALECT_SHEET_FILE = FOLDER / "dialect_to_label.xlsx"
LABELS_FILE = Path("data/customer_labels.csv")
# The first 299 messages are the test. The rest help to choose a model and its threshold.
TEST_SIZE = 299
TUNING_LABELS_FILE = Path("data/customer_tuning_labels.csv")
MESSAGES_VERSION = "5e1498bfa6e2"

TWEETS = 200
# Tweets have few positive messages, so reviews are chosen by their stars to add more.
REVIEWS_PER_COMPANY = {1: 24, 0: 9, -1: 17}
COMPANIES = ("talbat", "swvl", "telecom_egypt")  # the smaller ones share a fourth group
WORDS = (3, 50)
ARABIC = re.compile(r"[\u0621-\u064a]")
# Under 1% of the tweets are replies written by the companies. Customers do not write
# these phrases, except a few who quote a reply, and those are left out too.
COMPANY_REPLY = re.compile(
    r"عميل(?:نا|تنا) العزيز|نفيدكم|(?:نسعد|نتشرف|يسعدنا) (?:دوما )?[بل]خدمت"
    r"|تواصلكم مع|لتواصلكم|شاكرين لكم|تزويدنا برقم|حياك الله،? ?أستاذ|بك في مدد"
)


def choose_messages(
    tweets: Sequence[str], reviews: pd.DataFrame, already_seen: Sequence[str]
) -> pd.DataFrame:
    """Pick the same messages every time. No model takes part, so none gets an advantage."""
    company = reviews["company"].where(reviews["company"].isin(COMPANIES), "other")
    pool = pd.concat(
        [
            pd.DataFrame({"raw": list(tweets), "source": "tweet", "group": "tweet"}),
            pd.DataFrame(
                {
                    "raw": reviews["review_description"],
                    "source": "review",
                    "group": company + " " + reviews["rating"].astype(str),
                    "rating": reviews["rating"].astype("Int64"),
                    "company": reviews["company"],
                }
            ),
        ]
    )
    pool = pool[~pool["raw"].map(clean_text).str.contains(COMPANY_REPLY)]
    pool["key"] = pool["raw"].map(dedup_key)
    seen_keys = [dedup_key(text) for text in already_seen]
    pool = pool[pool["key"].map(is_usable) & ~pool["key"].isin(set(seen_keys))]
    pool = pool.sort_values(["key", "raw", "group", "company"]).drop_duplicates("key")

    sizes = {"tweet": TWEETS}
    for name in (*COMPANIES, "other"):
        sizes |= {f"{name} {rating}": size for rating, size in REVIEWS_PER_COMPANY.items()}
    parts = []
    for group, size in sizes.items():
        rows = pool[pool["group"] == group]
        # A few spare ones, because some may be almost the same as a training message.
        rows = rows.sample(min(len(rows), size * 3), random_state=0)
        rows = rows[~near_duplicates(rows["key"].tolist(), seen_keys)]
        if len(rows) < size:
            raise ValueError(f"Only {len(rows)} usable messages in '{group}', but {size} needed")
        parts.append(rows.head(size))

    chosen = pd.concat(parts).sample(frac=1, random_state=0).reset_index(drop=True)
    return chosen.assign(
        number=range(1, len(chosen) + 1),
        id=chosen["key"].map(lambda key: hashlib.sha256(key.encode()).hexdigest()[:12]),
        text=chosen["raw"].map(clean_text),
    )[["number", "id", "text", "source", "company", "rating"]]


def is_usable(key: str) -> bool:
    """Long enough to mean something, short enough for a message, and mostly Arabic."""
    words = key.split()
    arabic = sum(bool(ARABIC.search(word)) for word in words)
    return WORDS[0] <= len(words) <= WORDS[1] and arabic >= len(words) / 2


def load_sources() -> tuple[list[str], pd.DataFrame]:
    """Download all customer care tweets and all company reviews."""
    tweets_path, reviews_path = RAW_DIR / "customer_tweets.zip", RAW_DIR / "customer_reviews.zip"
    fetch(TWEETS_URL, TWEETS_SHA256, tweets_path)
    fetch(REVIEWS_URL, REVIEWS_SHA256, reviews_path)
    with zipfile.ZipFile(tweets_path) as archive:
        tweets = [tweet["fullText"] for tweet in json.loads(archive.read("data.json"))]
    with zipfile.ZipFile(reviews_path) as archive, archive.open("CompanyReviews.csv") as file:
        reviews = pd.read_csv(file).dropna(subset="review_description")
    return tweets, reviews


def load_messages() -> pd.DataFrame:
    """Choose the 400 messages again, exactly the ones that were given to the person."""
    messages = choose_messages(*load_sources(), load_split("train")["text"].tolist())
    version = hashlib.sha256("".join(messages["id"]).encode()).hexdigest()[:12]
    if version != MESSAGES_VERSION:
        raise RuntimeError(f"These are not the labelled messages: {version}")
    return messages


def split_messages(messages: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The test messages, and the ones used to choose a model and its threshold."""
    is_test = messages["number"] <= TEST_SIZE
    return messages[is_test].reset_index(drop=True), messages[~is_test].reset_index(drop=True)


def save_labels(messages: pd.DataFrame, sheet: Path, target: Path) -> pd.DataFrame:
    """Keep the finished labels by message id, without the text, so they can be shared."""
    labels = messages.merge(read_sheet(sheet), on="number")[["id", "label", "source"]]
    labels.to_csv(target, index=False, lineterminator="\n")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["choose", "save-labels", "choose-dialect"])
    step = parser.parse_args().step

    messages = load_messages()
    if step == "choose":
        write_sheet(messages, SHEET_FILE)  # stops here if someone already started labelling
        print(f"Wrote {len(messages)} messages to {SHEET_FILE}")
        return
    if step == "choose-dialect":
        write_sheet(messages, DIALECT_SHEET_FILE, DIALECT)
        print(f"Wrote {len(messages)} messages to {DIALECT_SHEET_FILE}")
        return
    test, tuning = split_messages(messages)
    for name, chosen, target in (
        ("test", test, LABELS_FILE),
        ("tuning", tuning, TUNING_LABELS_FILE),
    ):
        labels = save_labels(chosen, SHEET_FILE, target)
        print(f"{name}: {len(labels)} labels, {labels['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
