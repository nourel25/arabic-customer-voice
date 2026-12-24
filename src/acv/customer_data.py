"""Customer messages for training. None of them is, or is almost, an evaluation message.

ASAD often labels a calm complaint neutral. These sources count it as negative, like we do.

Run with: python -m acv.customer_data
"""

import hashlib
import json
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from acv.customers import COMPANY_REPLY, KAGGLE, is_usable, load_messages, load_sources
from acv.data import RAW_DIR, evaluation_texts, fetch, near_duplicates
from acv.evaluate import LABELS
from acv.text import clean_text, dedup_key

# Tweets to four Saudi banks, labelled by two people each (GPL-3.0 licence).
BANKS_URL = (
    "https://raw.githubusercontent.com/iwan-rg/Saudi-Bank-Sentiment-Dataset/"
    "32e7f6e12a81d1a4a0de613a35f9147ba75df19c/data_Saudi_banks.xlsx"
)
BANKS_SHA256 = "5e8b78af022ba95e1d1dbc3401fc877d4b393253f07719b6b57c4334aff837c8"
# Tweets about three Saudi telecom companies, labelled by three people (CC BY 4.0 paper).
ARACUST_URL = KAGGLE + "alhanouf6051/aracust?datasetVersionNumber=1"
ARACUST_SHA256 = "9307827b8f739bf881bf979a4b46ff2c3d9be140fbc4ffae3d12d5f12e61184a"

DATA_FILE = Path("data/processed/customers.parquet")
TWEETS_FILE = Path("data/processed/customer_tweets.parquet")
# Messages from the running API that a person labelled (see acv.review). May not exist.
REVIEWED_FILE = Path("data/processed/reviewed.parquet")
REVIEW = "review"
MANIFEST_FILE = Path("data/customer_manifest.json")

PER_GROUP = 3000  # most messages of one label from one source
TWEETS_FOR_LLM = 4000

# Many reviews with a good rating are complaints or praise with a "but". Keep plain praise.
PRAISE = re.compile(
    r"ممتاز|رائع|روع[هة]|جميل|شكر|حلو|[أا]فضل|[أا]حسن|سهل|جيد|كويس|خوش|مفيد|تسلم|يعطيكم العافي[هة]"
)
NOT_ONLY_PRAISE = re.compile(
    r"\b(?:بس|لكن|لاكن|ولكن|ولاكن|إلا|الا|مش|مو|ما|لا|غير|ياريت|ليت|اتمنى|أتمنى|لو|كان|كانت)\b"
    r"|مشكل|سي[ئء]|فاشل|زفت"
)

# How the banks file was cleaned before it was published.
BANK_LETTERS = str.maketrans("أإآةىؤئ٠١٢٣٤٥٦٧٨٩", "اااهيوء0123456789")
NOT_IN_BANKS = re.compile(r"\b(?:USER|URL|EMAIL)\b|[^\w\s؟?!.%٪-]")


def is_clear_praise(text: str) -> bool:
    return bool(PRAISE.search(text)) and not NOT_ONLY_PRAISE.search(text)


def build_customer_data(
    rows: pd.DataFrame, keep_out: Sequence[str], per_group: int = PER_GROUP
) -> tuple[pd.DataFrame, dict]:
    """Clean rows (text, label, source), and drop whatever is close to a keep_out text."""
    data = rows.assign(text=rows["text"].map(clean_text), key=rows["text"].map(dedup_key))
    report = {"input_rows": len(data)}

    def drop(reason: str, bad: pd.Series) -> None:
        nonlocal data
        report[f"dropped_{reason}"] = int(bad.sum())
        data = data[~bad.astype(bool)]

    def from_others() -> pd.Series:
        return data["source"] != REVIEW

    # A person already read the reviewed messages, so the filters below are not for them. The
    # second one would drop Arabic in Latin letters, which is what a review often looks for.
    drop("company_reply", from_others() & data["text"].str.contains(COMPANY_REPLY))
    drop("unusable", from_others() & ~data["key"].map(is_usable).astype(bool))
    # Our own labels follow our own rules, so they win over the same message in another source.
    reviewed = data.loc[data["source"] == REVIEW, "key"]
    drop("reviewed_again", from_others() & data["key"].isin(reviewed))
    drop("conflicting_labels", data.groupby("key")["label"].transform("nunique") > 1)
    data = data.sort_values(["key", "source", "text"])  # the same result in any input order
    drop("duplicate", data.duplicated("key"))
    keep_out_keys = [dedup_key(text) for text in keep_out]
    drop(
        "near_evaluation",
        pd.Series(near_duplicates(data["key"].tolist(), keep_out_keys), index=data.index),
    )
    data = data.sample(frac=1, random_state=0)
    drop("over_limit", data.groupby(["source", "label"]).cumcount() >= per_group)
    return data.assign(id=data["key"].map(_id))[["id", "text", "label", "source"]].reset_index(
        drop=True
    ), report


def reviewed_messages(file: Path = REVIEWED_FILE) -> tuple[pd.DataFrame, list[str]]:
    """Labels from the review files for training, and the texts that are kept for testing."""
    if not file.exists():
        return pd.DataFrame(columns=["text", "label", "source"]), []
    data = pd.read_parquet(file)
    training = data.loc[data["use"] == "train", ["text", "label"]].assign(source=REVIEW)
    return training, data.loc[data["use"] == "test", "text"].tolist()


def choose_tweets(
    tweets: Sequence[str], keep_out: Sequence[str], count: int = TWEETS_FOR_LLM
) -> pd.DataFrame:
    """Random customer care tweets without labels, for an LLM to label."""
    rows = pd.DataFrame({"text": list(tweets)}).assign(label="", source="customer_care")
    chosen, _ = build_customer_data(rows, keep_out, per_group=count)
    if len(chosen) < count:
        raise ValueError(f"Only {len(chosen)} usable tweets, but {count} needed")
    return chosen[["id", "text"]]


def agreed_labels(tweets: pd.DataFrame, predictions: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Label tweets with the answer of the LLMs, and leave out the ones they disagree on."""
    answers = pd.concat(
        [
            rows.set_index("id").loc[tweets["id"], list(LABELS)].idxmax(axis=1)
            for rows in predictions
        ],
        axis=1,
    )
    agreed = (answers.nunique(axis=1) == 1).to_numpy()
    data = tweets.assign(label=answers.iloc[:, 0].to_numpy(), source="llm")
    return data.loc[agreed, ["id", "text", "label", "source"]].reset_index(drop=True)


def in_bank_style(text: str) -> str:
    return " ".join(NOT_IN_BANKS.sub(" ", text).translate(BANK_LETTERS).split())


def mix_writing_styles(data: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Write a random half of the training messages the way the banks file is written.

    That file is all negative here. Without this, a model learns that its spelling and its
    missing emoji mean "negative", instead of learning from the words.
    """
    chosen = pd.Series(np.random.default_rng(seed).random(len(data)) < 0.5, index=data.index)
    return data.assign(text=data["text"].mask(chosen, data["text"].map(in_bank_style)))


def _id(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def _version(data: pd.DataFrame) -> str:
    content = data.sort_values("id").to_csv(index=False, header=False, lineterminator="\n")
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def _labelled_rows(reviews: pd.DataFrame) -> pd.DataFrame:
    """All labelled sources in one table (text, label, source)."""
    banks_path, aracust_path = RAW_DIR / "saudi_banks.xlsx", RAW_DIR / "aracust.zip"
    fetch(BANKS_URL, BANKS_SHA256, banks_path)
    fetch(ARACUST_URL, ARACUST_SHA256, aracust_path)

    banks = pd.read_excel(banks_path, usecols=["Tweet", "Final annotation"])
    # Only the negative ones. Many of its neutral and positive tweets describe a problem.
    banks["label"] = banks["Final annotation"].map({"NEG": "negative"})
    with zipfile.ZipFile(aracust_path) as archive, archive.open("AraCust.xlsx") as file:
        aracust = pd.read_excel(file).rename(columns=str.strip)
    # A middle rating mixes praise and complaints, so it says nothing about the label.
    text = reviews["review_description"]
    praise = (reviews["rating"] == 1) & text.map(is_clear_praise)
    rating = pd.Series("", index=reviews.index).mask(praise, "positive")
    rating = rating.mask(reviews["rating"] == -1, "negative")
    parts = {
        "banks": (banks["Tweet"], banks["label"]),
        "aracust": (aracust["Tweet"], aracust["Label"].str.lower()),
        "reviews": (text, rating.replace("", None)),
    }
    return pd.concat(
        [pd.DataFrame({"text": t, "label": y, "source": name}) for name, (t, y) in parts.items()],
        ignore_index=True,
    ).dropna()


def main() -> None:
    tweets, reviews = load_sources()
    reviewed, reviewed_test = reviewed_messages()
    keep_out = [*evaluation_texts(), *load_messages()["text"], *reviewed_test]
    rows = pd.concat([_labelled_rows(reviews), reviewed], ignore_index=True)
    data, report = build_customer_data(rows, keep_out)
    for_llm = choose_tweets(tweets, [*keep_out, *data["text"]])

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(DATA_FILE, index=False)
    for_llm.to_parquet(TWEETS_FILE, index=False)
    manifest = {
        "version": f"customers-{_version(data)}",
        "tweets_version": f"tweets-{_version(for_llm)}",
        "source_sha256": {BANKS_URL: BANKS_SHA256, ARACUST_URL: ARACUST_SHA256},
        "rows": len(data),
        "tweets_for_llm": len(for_llm),
        "cleaning": report,
        "labels_per_source": pd.crosstab(data["source"], data["label"]).to_dict("index"),
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
