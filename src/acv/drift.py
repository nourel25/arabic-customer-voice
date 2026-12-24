"""Do the messages still look like they did in a normal period?

Run with: python -m acv.drift --split 2026-12-24T07:00:00
Everything logged before that moment is the normal period; the rest is compared with it.
"""

import argparse
import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from acv.evaluate import LABELS
from acv.prediction_log import read_log

LOG_DIR = Path("data/predictions")
REPORT_FILE = Path("reports/drift/report.md")
MIN_MESSAGES = 200  # with fewer, PSI moves a lot by chance
# The usual reading of PSI: below 0.1 nothing changed, above 0.25 it clearly did.
WATCH, CHANGED = 0.1, 0.25
BINS = {
    "characters": (10, 25, 50, 100, 200, 400),
    "pieces_per_word": (1.1, 1.25, 1.5, 2, 3),
    "confidence": (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
}


def psi(reference: np.ndarray, current: np.ndarray) -> float:
    """Population stability index of two lists of counts: 0 when the shares are equal."""
    # Half a message in every group, so an empty one does not give infinity.
    p = (reference + 0.5) / (reference + 0.5).sum()
    q = (current + 0.5) / (current + 0.5).sum()
    return float(((q - p) * np.log(q / p)).sum())


def compare(reference: Sequence[dict], current: Sequence[dict]) -> list[dict]:
    """One result per feature. The model's own labels and confidence are features too."""
    for name, rows in (("normal", reference), ("current", current)):
        if len(rows) < MIN_MESSAGES:
            raise ValueError(f"Need {MIN_MESSAGES} {name} messages, there are {len(rows)}")
    results = []
    for feature, edges in BINS.items():
        a, b = _values(reference, feature), _values(current, feature)
        value = psi(*(np.bincount(np.digitize(x, edges), minlength=len(edges) + 1) for x in (a, b)))
        results.append(_result(feature, value, f"mean {a.mean():.2f}", f"mean {b.mean():.2f}"))
    counts = [
        np.array([sum(row["label"] == label for row in rows) for label in LABELS])
        for rows in (reference, current)
    ]
    shares = [
        ", ".join(f"{label} {n / c.sum():.0%}" for label, n in zip(LABELS, c, strict=True))
        for c in counts
    ]
    results.append(_result("label", psi(*counts), *shares))
    return results


def _values(rows: Sequence[dict], feature: str) -> np.ndarray:
    if feature == "characters":
        return np.array([len(row["text"]) for row in rows])
    return np.array([row[feature] for row in rows])


def _result(feature: str, value: float, before: str, now: str) -> dict:
    status = "stable" if value < WATCH else "watch" if value < CHANGED else "changed"
    return {"feature": feature, "psi": value, "status": status, "before": before, "now": now}


def to_markdown(results: Sequence[dict], reference: int, current: int) -> str:
    changed = [result["feature"] for result in results if result["status"] == "changed"]
    verdict = f"Changed: {', '.join(changed)}." if changed else "Nothing clearly changed."
    lines = [
        "# Drift report",
        "",
        f"{verdict} Compared {current} messages with {reference} from the normal period.",
        "",
        "| Feature | PSI | Status | Normal period | Now |",
        "|---|---|---|---|---|",
        *(
            f"| {r['feature']} | {r['psi']:.2f} | {r['status']} | {r['before']} | {r['now']} |"
            for r in results
        ),
        "",
        f"PSI below {WATCH} is stable, and above {CHANGED} is changed. A change means that the",
        "messages are different, not that the answers are wrong. To know that, label the review",
        "file: `python -m acv.review make`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=LOG_DIR)
    parser.add_argument("--split", type=dt.datetime.fromisoformat, required=True, help="UTC time")
    args = parser.parse_args()
    split = args.split if args.split.tzinfo else args.split.replace(tzinfo=dt.UTC)

    rows = read_log(args.log)
    before = [row for row in rows if dt.datetime.fromisoformat(row["time"]) < split]
    after = rows[len(before) :]
    report = to_markdown(compare(before, after), len(before), len(after))
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
