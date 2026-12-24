"""Download ASAD, clean it, remove duplicates and split it.

Run with: python -m acv.data
"""

import hashlib
import json
import shutil
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from acv.evaluate import LABELS
from acv.text import clean_text, dedup_key

SOURCE = (
    "https://raw.githubusercontent.com/asalhi/KAUST_Sen_Ana/"
    "94363e2b6f3e93d8695e689e7df3581274b307c0/"
)
TRAIN_FILE = "train_files/train_all.csv"
TRAIN_SHA256 = "9e67bd50c1b1c564cc39641bee3584cf0a7ca741a7062e64777329a93c1eb123"
OFFICIAL_TEST_FILE = "test_files/test1_with_text.csv"
OFFICIAL_TEST_SHA256 = "c13c3ede2df6c6c70352e88811238701caa491829aaf3b04310256a6dc0045d6"

RAW_DIR = Path("data/raw")
PROCESSED_FILE = Path("data/processed/asad.parquet")
MANIFEST_FILE = Path("data/manifest.json")

# Cosine similarity between the two messages' sets of words. The small margin keeps a
# pair at exactly 0.9 on the same side on every machine, whatever its rounding.
NEAR_DUPLICATE = 0.9 - 1e-5


def fetch(url: str, sha256: str, target: Path) -> None:
    """Download a file once, and refuse it if its content is not what we reviewed."""
    if target.exists() and _sha256(target) == sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    if _sha256(partial) != sha256:
        partial.unlink()
        raise ValueError(f"Unexpected checksum for {url}")
    partial.replace(target)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_split(key: str) -> str:
    """Choose a split from the text itself, so a message keeps its split forever."""
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    if bucket < 80:
        return "train"
    return "validation" if bucket < 90 else "test"


def near_duplicates(candidates: Sequence[str], references: Sequence[str]) -> np.ndarray:
    """Mark candidates that share about 90% of their words with any reference."""
    found = np.zeros(len(candidates), dtype=bool)
    if len(candidates) == 0 or len(references) == 0:
        return found
    words = CountVectorizer(token_pattern=r"\S+", binary=True, dtype=np.float32)
    words.fit([*candidates, *references])
    reference_vectors = normalize(words.transform(references)).T.tocsr()
    candidate_vectors = normalize(words.transform(candidates))
    for start in range(0, len(candidates), 1000):  # in chunks, to keep memory low
        similarity = candidate_vectors[start : start + 1000] @ reference_vectors
        found[start : start + 1000] = similarity.max(axis=1).toarray().ravel() >= NEAR_DUPLICATE
    return found


def build_dataset(
    raw: pd.DataFrame, official_test_texts: Sequence[str]
) -> tuple[pd.DataFrame, dict]:
    """Turn raw rows (id, text, label) into clean, unique, split rows plus a count report."""
    unexpected = set(raw["label"]) - set(LABELS)
    if unexpected:
        raise ValueError(f"Unexpected labels: {sorted(unexpected)}")

    data = raw.assign(key=raw["text"].map(dedup_key))
    report = {"input_rows": len(data)}

    def drop(reason: str, rows: pd.Series) -> None:
        nonlocal data
        report[f"dropped_{reason}"] = int(rows.sum())
        data = data[~rows]

    official_keys = [key for text in official_test_texts if (key := dedup_key(text))]
    drop("no_words", data["key"] == "")
    drop("in_official_test", data["key"].isin(set(official_keys)))
    drop("conflicting_labels", data.groupby("key")["label"].transform("nunique") > 1)
    drop("duplicate", data.duplicated("key"))

    data = data.assign(text=data["text"].map(clean_text), split=data["key"].map(assign_split))
    is_train = data["split"] == "train"
    leaked = pd.Series(False, index=data.index)
    leaked[is_train] = near_duplicates(
        data.loc[is_train, "key"].tolist(), data.loc[~is_train, "key"].tolist() + official_keys
    )
    drop("near_evaluation", leaked)

    return data[["id", "text", "label", "split"]].reset_index(drop=True), report


def dataset_version(data: pd.DataFrame) -> str:
    """A name that changes whenever any message, label or split changes."""
    rows = data.sort_values("id")[["id", "split", "label", "text"]]
    content = rows.to_csv(index=False, header=False, lineterminator="\n")
    return f"asad-{hashlib.sha256(content.encode()).hexdigest()[:12]}"


def load_split(
    split: str, path: Path = PROCESSED_FILE, *, final_evaluation: bool = False
) -> pd.DataFrame:
    """Read one split. The test split stays locked until the final evaluation."""
    if split == "test" and not final_evaluation:
        raise PermissionError("The test split is only for the final evaluation")
    return pd.read_parquet(path, filters=[("split", "==", split)])


def evaluation_texts() -> list[str]:
    """Every message used to evaluate, without labels, so that training can avoid them."""
    splits = pd.read_parquet(PROCESSED_FILE, columns=["text", "split"])
    official = pd.read_csv(RAW_DIR / Path(OFFICIAL_TEST_FILE).name, dtype=str)["Text"]
    return [*splits.loc[splits["split"] != "train", "text"], *official.dropna()]


def main() -> None:
    train_path = RAW_DIR / Path(TRAIN_FILE).name
    official_test_path = RAW_DIR / Path(OFFICIAL_TEST_FILE).name
    fetch(SOURCE + TRAIN_FILE, TRAIN_SHA256, train_path)
    fetch(SOURCE + OFFICIAL_TEST_FILE, OFFICIAL_TEST_SHA256, official_test_path)

    raw = pd.read_csv(train_path, dtype=str).rename(
        columns={"Tweet_id": "id", "Text": "text", "sentiment": "label"}
    )
    official_test = pd.read_csv(official_test_path, dtype=str)
    data, report = build_dataset(raw, official_test["Text"])

    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(PROCESSED_FILE, index=False)
    manifest = {
        "version": dataset_version(data),
        "source": SOURCE,
        "source_sha256": {TRAIN_FILE: TRAIN_SHA256, OFFICIAL_TEST_FILE: OFFICIAL_TEST_SHA256},
        "rows": len(data),
        "cleaning": report,
        "labels_per_split": pd.crosstab(data["split"], data["label"]).to_dict("index"),
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
