"""The served model must give the same answers as the trained one."""

import json
import subprocess
import sys

import numpy as np
import pytest
from tiny_model import LABEL_ORDER
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import BertProcessing
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from acv.export import export_model
from acv.predictor import Predictor, pieces_per_word
from acv.text import clean_text
from acv.train import predict_labels, predict_probabilities

MESSAGES = ["خدمة سيئة جدا", "متى يفتح الفرع", "شكرا", "الطلب ماوصلش لسه " * 40, "👍", "زرافة"]


def original(trained, texts):
    model = AutoModelForSequenceClassification.from_pretrained(trained)
    return model, AutoTokenizer.from_pretrained(trained), [clean_text(text) for text in texts]


def test_served_probabilities_equal_the_trained_ones(tiny_trained, tiny_exported):
    expected = predict_probabilities(*original(tiny_trained, MESSAGES))

    served = Predictor(tiny_exported).predict(MESSAGES)

    for row, answer in zip(expected, served, strict=True):
        by_label = {LABEL_ORDER[i]: value for i, value in enumerate(row)}
        assert answer.probabilities == pytest.approx(by_label, abs=1e-5)


def test_served_labels_follow_the_saved_threshold(tiny_trained, tiny_exported):
    labels, confidence = predict_labels(*original(tiny_trained, MESSAGES))

    served = Predictor(tiny_exported).predict(MESSAGES)

    assert [answer.label for answer in served] == labels
    assert [answer.confidence for answer in served] == pytest.approx(confidence.tolist(), abs=1e-5)


def test_a_message_gets_the_same_answer_alone_and_in_a_batch(tiny_exported):
    predictor = Predictor(tiny_exported)

    together = predictor.predict(MESSAGES)
    alone = [predictor.predict([message])[0] for message in MESSAGES]

    for a, b in zip(together, alone, strict=True):
        assert a.label == b.label
        assert a.probabilities == pytest.approx(b.probabilities, abs=1e-5)


def test_messages_are_cleaned_the_way_training_cleaned_them(tiny_exported):
    predictor = Predictor(tiny_exported)

    [raw, clean] = predictor.predict(["@ahmad الطلب 0501234567 ماوصلش", "USER الطلب NUM ماوصلش"])

    assert raw.probabilities == pytest.approx(clean.probabilities, abs=1e-6)


def test_unfamiliar_words_are_cut_into_more_pieces():
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "شكرا", "l", "##e", "##s", "##a", "!"]
    pieces = WordPiece({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]")
    tokenizer = Tokenizer(pieces)
    tokenizer.pre_tokenizer = BertPreTokenizer()
    tokenizer.post_processor = BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    tokenizer.enable_padding()

    known, unfamiliar, cut = tokenizer.encode_batch(["شكرا شكرا !", "lessa", "شكرا lessa"])

    assert pieces_per_word(known) == 1
    assert pieces_per_word(unfamiliar) == 5
    assert pieces_per_word(cut) == 3


def test_no_messages_give_no_answers(tiny_exported):
    assert Predictor(tiny_exported).predict([]) == []


def test_smaller_model_is_smaller_and_still_close(tiny_trained, tiny_exported, tmp_path):
    small = export_model(tiny_trained, tmp_path / "small", quantize=True)

    assert (small / "model.onnx").stat().st_size < (tiny_exported / "model.onnx").stat().st_size
    pairs = zip(
        Predictor(tiny_exported).predict(MESSAGES), Predictor(small).predict(MESSAGES), strict=True
    )
    gaps = [abs(a.probabilities[k] - b.probabilities[k]) for a, b in pairs for k in a.probabilities]
    assert np.max(gaps) < 0.1


def test_the_version_of_the_model_travels_with_it(tiny_trained, tmp_path):
    folder = export_model(tiny_trained, tmp_path / "model", version="v2-customers")

    assert Predictor(folder).version == "v2-customers"
    assert json.loads((folder / "config.json").read_text("utf-8"))["negative_threshold"] == 0.2


def test_serving_needs_no_training_libraries():
    """They would add gigabytes to the image."""
    heavy = "{'torch', 'transformers', 'pandas', 'sklearn'}"
    code = f"import sys, acv.predictor; print(sorted({heavy} & set(sys.modules)))"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.stdout.strip() == "[]", result.stderr
