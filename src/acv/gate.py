"""Quality gate: stop a model that is weaker than the agreed floors.

It runs in CI from the saved reports, because the data and the weights are not in the
repository. Scores are computed again from the confusion matrices, so nobody can pass by
editing a score. It cannot prove that the reports belong to the weights; the registry
keeps both together.

Run with: python -m acv.gate
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from acv.evaluate import complaint_scores, macro_f1

# The served model minus 0.03 on 97 customer messages, which is a noisy measurement, and
# minus 0.01 on ASAD validation. Fixed, so that many small drops cannot add up.
FLOORS = {
    "customer_macro_f1": 0.81,
    "customer_negative_recall": 0.80,
    "asad_macro_f1": 0.776,
}
SERVED_FILE = Path("reports/serving/served.json")
REPORTS_DIR = Path("reports")
MOST_LIKELY = "most likely"


def check(numbers: Mapping[str, float]) -> list[str]:
    """Return one line per problem. An empty list means that the model passes."""
    problems = []
    for metric, floor in FLOORS.items():
        value = numbers.get(metric)
        if value is None:
            problems.append(f"{metric} is missing")
        elif value < floor:
            problems.append(f"{metric} is {value:.3f}, below {floor}")
    return problems


def collect(run: str, rule: str = MOST_LIKELY, reports: Path = REPORTS_DIR) -> dict[str, float]:
    """The numbers of one training run that the gate needs."""
    if rule != MOST_LIKELY:
        raise ValueError(f"The training reports are for the most likely label, not for: {rule}")
    training = _read(reports / "training" / f"{run}.json")
    numbers = {"asad_macro_f1": macro_f1(training["confusion_matrix"])}
    for row in _read(reports / "tuning" / "results.json"):
        if (row["model"], row["rule"]) == (run, rule):
            matrix = row["confusion_matrix"]
            numbers["customer_macro_f1"] = macro_f1(matrix)
            numbers["customer_negative_recall"] = complaint_scores(matrix)["negative_recall"]
    return numbers


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("served", type=Path, nargs="?", default=SERVED_FILE)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    served = _read(args.served)
    numbers = collect(served["run"], served["rule"], args.reports)
    print(f"Model: {served['run']}")
    for metric, floor in FLOORS.items():
        print(f"  {metric}: {numbers.get(metric, np.nan):.3f} (floor {floor})")
    problems = check(numbers)
    print("\n".join(["FAILED", *problems]) if problems else "Passed")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
