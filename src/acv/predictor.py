"""Classify messages with the exported model. This is the code inside the API image.

It needs onnxruntime and tokenizers, not PyTorch, which keeps the image small.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Encoding, Tokenizer

from acv.decision import decide
from acv.text import clean_text

MODEL_FILE = "model.onnx"
CONFIG_FILE = "config.json"
TOKENIZER_FILE = "tokenizer.json"


@dataclass(frozen=True)
class Answer:
    label: str
    confidence: float  # probability of the chosen label
    probabilities: dict[str, float]
    pieces_per_word: float  # high when the model does not know this kind of writing


def pieces_per_word(encoded: Encoding) -> float:
    """Into how many pieces the tokenizer had to cut an average word.

    The model can be sure and wrong about writing it never learned, such as Arabic in Latin
    letters. Then its confidence looks normal, but the words fall apart into pieces.
    """
    words = [word for word in encoded.word_ids if word is not None]
    return len(words) / max(1, len(set(words)))


class Predictor:
    def __init__(self, folder: Path, threads: int = 0):
        """`threads=0` lets onnxruntime use every core."""
        folder = Path(folder)
        config = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
        self.version: str = config["version"]
        self._labels: list[str] = config["labels"]
        self._threshold: float | None = config["negative_threshold"]
        self._tokenizer = Tokenizer.from_file(str(folder / TOKENIZER_FILE))
        self._tokenizer.enable_truncation(config["max_length"])
        self._tokenizer.enable_padding(pad_id=config["pad_id"], pad_token=config["pad_token"])
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(
            str(folder / MODEL_FILE), options, providers=["CPUExecutionProvider"]
        )

    def predict(self, messages: Sequence[str], batch_size: int = 32) -> list[Answer]:
        """Answer every message, in the order given."""
        texts = [clean_text(message) for message in messages]
        probabilities = np.zeros((len(texts), len(self._labels)), dtype=np.float32)
        pieces = np.zeros(len(texts))
        # Similar lengths together, so short messages do not wait for long ones.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            encoded = self._tokenizer.encode_batch([texts[i] for i in batch])
            probabilities[batch] = self._probabilities(encoded)
            pieces[batch] = [pieces_per_word(row) for row in encoded]
        labels, confidence = decide(probabilities, self._labels, self._threshold)
        return [
            Answer(
                label, float(sure), dict(zip(self._labels, row.tolist(), strict=True)), float(cut)
            )
            for label, sure, row, cut in zip(labels, confidence, probabilities, pieces, strict=True)
        ]

    def _probabilities(self, encoded: list[Encoding]) -> np.ndarray:
        [logits] = self._session.run(
            None,
            {
                "input_ids": np.array([row.ids for row in encoded], dtype=np.int64),
                "attention_mask": np.array([row.attention_mask for row in encoded], dtype=np.int64),
            },
        )
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)
