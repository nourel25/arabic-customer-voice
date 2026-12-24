"""Choose logged messages for a person to label, and keep the answers for the next training.

Run with:
    python -m acv.review make                          # writes data/review/<today>.xlsx
    python -m acv.review save data/review/<day>.xlsx   # after the yellow column is filled in
"""

import argparse
import datetime as dt
import hashlib
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from acv.customer_data import REVIEWED_FILE
from acv.data import near_duplicates
from acv.labeling import read_sheet, write_sheet
from acv.prediction_log import read_log
from acv.text import dedup_key

LOG_DIR = Path("data/predictions")
REVIEW_DIR = Path("data/review")
# The same limits as in monitoring/alerts.yml.
UNSURE, UNFAMILIAR = 0.6, 2.0
# Random messages are the only way to find where the model is sure and wrong. Half of the file,
# because they stand for almost 90% of the traffic when the quality is estimated.
RANDOM_SHARE = 0.5
KEPT_FOR_TEST = 30  # percent of the labels that never go into training
# When to train again (see docs/explain/07-drift-and-review.md).
MIN_MESSAGES, MIN_ACCURACY = 200, 0.75
MIN_COMPLAINTS, MIN_COMPLAINT_RECALL = 50, 0.70


def choose_for_review(
    rows: Sequence[dict], count: int, known: Sequence[str] = (), seed: int = 0
) -> pd.DataFrame:
    """Half messages that look difficult, and half random ones."""
    data = _different_messages(rows)
    data = data[~data["key"].isin([dedup_key(text) for text in known])]
    data = data.sample(frac=1, random_state=seed)
    difficult = data[data["reason"] != "random"].head(count - round(count * RANDOM_SHARE))
    others = data[data["reason"] == "random"].head(count - len(difficult))
    chosen = pd.concat([difficult, others]).sample(frac=1, random_state=seed)
    chosen = chosen.reset_index(drop=True)
    return chosen.assign(number=chosen.index + 1).drop(columns="key")


def estimate_quality(reviewed: pd.DataFrame, rows: Sequence[dict]) -> dict:
    """How good the current model is over all logged messages, judged by the reviewed ones.

    Many reviewed messages are difficult on purpose. So each kind of message is counted by its
    share of the log, not by its share of the review file.
    """
    logged = _different_messages(rows)
    people = reviewed.assign(key=reviewed["text"].map(dedup_key))[["key", "label"]]
    both = people.merge(logged, on="key", suffixes=("_person", "_model"))
    both["right"] = both["label_person"] == both["label_model"]
    both["complaint"] = both["label_person"] == "negative"
    both["caught"] = both["right"] & both["complaint"]

    kinds = both.groupby("reason")[["right", "complaint", "caught"]].mean()
    counts = both["reason"].value_counts()
    share = logged["reason"].value_counts(normalize=True)
    result = {
        "messages": len(both),
        "complaints": int(both["complaint"].sum()),
        "by_kind": {kind: (int(counts[kind]), float(kinds["right"][kind])) for kind in kinds.index},
        "accuracy": None,
        "complaint_recall": None,
    }
    if set(share.index) == set(kinds.index):  # else one kind of message was never reviewed
        right, complaint, caught = kinds.mul(share, axis=0).sum()
        result["accuracy"] = float(right)
        result["complaint_recall"] = float(caught / complaint) if complaint else None
    return result


def describe(quality: dict) -> str:
    """The estimate in words, and whether it is time to train again."""
    lines = [
        f"  {kind}: the model was right on {right:.0%} of {count}"
        for kind, (count, right) in quality["by_kind"].items()
    ]
    accuracy, recall = quality["accuracy"], quality["complaint_recall"]
    if accuracy is None:
        return "\n".join([*lines, "No estimate: one kind of message was never reviewed"])
    lines.append(f"Over all logged messages: about {accuracy:.0%} right")
    if recall is not None:
        lines.append(f"Complaints caught: about {recall:.0%}")
    if quality["messages"] < MIN_MESSAGES:
        lines.append(f"Too early to decide: {quality['messages']} of {MIN_MESSAGES} labels")
    elif accuracy < MIN_ACCURACY:
        lines.append(f"Train again: accuracy is below {MIN_ACCURACY:.0%}")
    elif quality["complaints"] < MIN_COMPLAINTS:
        lines.append(f"Accuracy is fine. Complaints: {quality['complaints']} of {MIN_COMPLAINTS}")
    elif recall < MIN_COMPLAINT_RECALL:
        lines.append(f"Train again: fewer than {MIN_COMPLAINT_RECALL:.0%} of complaints are caught")
    else:
        lines.append("No need to train again")
    return "\n".join(lines)


def _different_messages(rows: Sequence[dict]) -> pd.DataFrame:
    """Messages answered by the current model, each once, with the reason to review it."""
    data = pd.DataFrame(rows)
    data = data[data["model_version"] == data["model_version"].iloc[-1]]
    data = data.assign(key=data["text"].map(dedup_key), reason="random")
    data = data[data["key"] != ""].drop_duplicates("key", keep="last")
    data.loc[data["confidence"] < UNSURE, "reason"] = "unsure"
    data.loc[data["pieces_per_word"] > UNFAMILIAR, "reason"] = "unfamiliar"
    return data


def save_reviewed(sheet: Path, target: Path, keep_out: Sequence[str]) -> pd.DataFrame:
    """Add the labels to the ones from earlier reviews, without any evaluation message.

    A part is kept to test the next model. The text decides which part, so it never changes.
    """
    texts = pd.read_excel(sheet, header=1, usecols=[0, 1], names=["number", "text"])
    data = texts.merge(read_sheet(sheet), on="number", validate="one_to_one")
    data["key"] = data["text"].map(dedup_key)
    hashes = [hashlib.sha256(key.encode()).hexdigest() for key in data["key"]]
    data["id"] = [f"r-{value[:12]}" for value in hashes]
    data["use"] = ["test" if int(value, 16) % 100 < KEPT_FOR_TEST else "train" for value in hashes]
    in_test = near_duplicates(data["key"].tolist(), [dedup_key(text) for text in keep_out])
    data = data.loc[~in_test, ["id", "text", "label", "use"]]
    if target.exists():
        data = pd.concat([pd.read_parquet(target), data])
    data = data.drop_duplicates("id", keep="last").reset_index(drop=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(target, index=False)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("make")
    making.add_argument("--count", type=int, default=100)
    saving = commands.add_parser("save")
    saving.add_argument("sheet", type=Path)
    for command in (making, saving):
        command.add_argument("--log", type=Path, default=LOG_DIR)
    args = parser.parse_args()

    if args.command == "make":
        known = pd.read_parquet(REVIEWED_FILE)["text"].tolist() if REVIEWED_FILE.exists() else []
        chosen = choose_for_review(read_log(args.log), args.count, known)
        sheet = REVIEW_DIR / f"{dt.date.today()}.xlsx"
        write_sheet(chosen, sheet)
        print(
            f"Wrote {len(chosen)} messages to {sheet}: {chosen['reason'].value_counts().to_dict()}"
        )
        return

    from acv.customers import load_messages
    from acv.data import evaluation_texts

    keep_out = [*evaluation_texts(), *load_messages()["text"]]
    reviewed = save_reviewed(args.sheet, REVIEWED_FILE, keep_out)
    print(f"{REVIEWED_FILE} now has {len(reviewed)} labelled messages")
    print(describe(estimate_quality(reviewed, read_log(args.log))))


if __name__ == "__main__":
    main()
