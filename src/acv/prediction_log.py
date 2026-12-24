"""Keep what the model answered, one file per day, without personal data.

The text is stored after `clean_text`, which masks phone numbers, long numbers, user names,
links and e-mails. Names of people inside a sentence are not masked, so the files are still
private: they stay on this computer and old days are deleted.
"""

import datetime as dt
import json
import threading
from collections.abc import Sequence
from pathlib import Path

from acv.predictor import Answer
from acv.text import clean_text


class PredictionLog:
    def __init__(self, folder: Path, keep_days: int = 30):
        self._folder, self._keep_days = Path(folder), keep_days
        self._lock = threading.Lock()  # requests are answered in several threads

    def write(
        self,
        texts: Sequence[str],
        answers: Sequence[Answer],
        model_version: str,
        now: dt.datetime | None = None,
    ) -> None:
        now = now or dt.datetime.now(dt.UTC)
        lines = [
            json.dumps(
                {
                    "time": now.isoformat(timespec="seconds"),
                    "model_version": model_version,
                    "text": clean_text(text),
                    "label": answer.label,
                    "confidence": round(answer.confidence, 4),
                    "pieces_per_word": round(answer.pieces_per_word, 3),
                },
                ensure_ascii=False,
            )
            for text, answer in zip(texts, answers, strict=True)
        ]
        file = self._folder / f"{now.date()}.jsonl"
        with self._lock:
            if not file.exists():
                self._folder.mkdir(parents=True, exist_ok=True)
                self._delete_before(now.date() - dt.timedelta(days=self._keep_days))
            with file.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join(lines) + "\n")

    def _delete_before(self, oldest: dt.date) -> None:
        for file in self._folder.glob("????-??-??.jsonl"):
            if file.stem < oldest.isoformat():
                file.unlink()


def read_log(folder: Path) -> list[dict]:
    """All logged predictions, oldest first."""
    rows = []
    for file in sorted(Path(folder).glob("????-??-??.jsonl")):
        lines = file.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                if number < len(lines):
                    raise ValueError(f"{file.name}, line {number} is broken") from error
                # The API stopped while it wrote the last line. The rest is fine.
    return rows
