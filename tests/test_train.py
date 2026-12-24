import json
from dataclasses import replace

import pandas as pd
import pytest
import torch
from safetensors.torch import load_file
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    BertForMaskedLM,
    BertTokenizerFast,
)

from acv.decision import set_threshold
from acv.evaluate import evaluate
from acv.train import TrainConfig, predict_labels, train

PHRASES = {
    "negative": ["خدمة سيئة", "تأخير سيئة جدا", "أسوأ خدمة"],
    "neutral": ["متى يفتح الفرع", "كم سعر الباقة", "وين الفرع"],
    "positive": ["خدمة ممتازة", "شكرا جدا", "ممتازة شكرا"],
}


@pytest.fixture
def messages():
    rows = [(text, label) for label, texts in PHRASES.items() for text in texts * 8]
    data = pd.DataFrame(rows, columns=["text", "label"])
    return data.assign(id=[str(i) for i in range(len(data))])


@pytest.fixture
def config(tmp_path):
    """A real but tiny BERT with random weights, so training takes about a second."""
    words = sorted({word for texts in PHRASES.values() for text in texts for word in text.split()})
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]), "utf-8")
    base = tmp_path / "tiny-bert"
    BertTokenizerFast(str(vocab), strip_accents=False).save_pretrained(base)
    torch.manual_seed(0)
    # Such a small network needs larger starting weights than a real one to learn at all.
    size = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    size["initializer_range"] = 0.3
    BertForMaskedLM(
        BertConfig(vocab_size=5 + len(words), intermediate_size=64, **size)
    ).save_pretrained(base)
    return TrainConfig(model=str(base), learning_rate=5e-3, epochs=3, batch_size=8)


def run(config, data, output, log=lambda epoch: None, data_version="asad-1"):
    return train(config, data, data, data_version, output, log=log)


def without_time(history):
    return [{k: v for k, v in epoch.items() if k != "seconds"} for epoch in history]


def test_training_learns_and_the_saved_model_gives_the_reported_score(messages, config, tmp_path):
    report = run(replace(config, epochs=10), messages, tmp_path / "run")

    assert report["macro_f1"] > 0.9
    assert report["macro_f1"] == max(epoch["macro_f1"] for epoch in report["history"])
    model = AutoModelForSequenceClassification.from_pretrained(tmp_path / "run" / "model")
    tokenizer = AutoTokenizer.from_pretrained(tmp_path / "run" / "model")
    predicted, confidence = predict_labels(model, tokenizer, messages["text"].tolist())
    assert evaluate(messages["label"], predicted)["macro_f1"] == report["macro_f1"]
    assert ((confidence > 1 / 3) & (confidence <= 1)).all()


def test_interrupted_run_continues_to_exactly_the_same_result(messages, config, tmp_path):
    def power_cut(epoch):
        if epoch["epoch"] == 1:
            raise KeyboardInterrupt

    expected = run(config, messages, tmp_path / "straight")
    with pytest.raises(KeyboardInterrupt):
        run(config, messages, tmp_path / "resumed", log=power_cut)
    epochs_after_resume = []
    actual = run(config, messages, tmp_path / "resumed", log=epochs_after_resume.append)

    assert [epoch["epoch"] for epoch in epochs_after_resume] == [2, 3]
    assert without_time(actual["history"]) == without_time(expected["history"])
    a, b = (
        AutoModelForSequenceClassification.from_pretrained(tmp_path / name / "model").state_dict()
        for name in ("straight", "resumed")
    )
    assert all(torch.equal(a[name], b[name]) for name in a)


def test_finished_run_is_not_trained_again(messages, config, tmp_path):
    first = run(config, messages, tmp_path / "run")
    epochs = []

    second = run(config, messages, tmp_path / "run", log=epochs.append)

    assert epochs == []
    assert second == json.loads(json.dumps(first))
    assert not (tmp_path / "run" / "checkpoint.pt").exists()


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("change", ["learning_rate", "data"])
def test_refuses_to_continue_a_run_made_with_other_settings(
    messages, config, tmp_path, finished, change
):
    def power_cut(epoch):
        raise KeyboardInterrupt

    if finished:
        run(config, messages, tmp_path / "run")
    else:
        with pytest.raises(KeyboardInterrupt):
            run(config, messages, tmp_path / "run", log=power_cut)

    other = replace(config, learning_rate=1e-5) if change == "learning_rate" else config
    version = "asad-2" if change == "data" else "asad-1"
    with pytest.raises(ValueError, match="different settings"):
        run(other, messages, tmp_path / "run", data_version=version)


def test_saved_predictions_do_not_contain_message_text(messages, config, tmp_path):
    run(config, messages, tmp_path / "run")

    saved = pd.read_parquet(tmp_path / "run" / "validation_predictions.parquet")
    assert list(saved.columns) == ["id", "label", "predicted", "confidence"]
    assert len(saved) == len(messages)


def test_half_precision_weights_are_trained_in_full_precision(messages, config, tmp_path):
    """Some models are published in half precision, which mixed-precision training rejects."""
    base = AutoModelForMaskedLM.from_pretrained(config.model)
    base.half().save_pretrained(config.model)

    run(config, messages, tmp_path / "run")

    weights = load_file(tmp_path / "run" / "model" / "model.safetensors")
    assert {weight.dtype for weight in weights.values()} == {torch.float32}


def test_saved_threshold_travels_with_the_model_and_is_used_by_every_prediction(
    messages, config, tmp_path
):
    run(replace(config, epochs=1), messages, tmp_path / "run")
    folder = tmp_path / "run" / "model"
    before = json.loads((folder / "config.json").read_text(encoding="utf-8"))

    report = set_threshold(folder, messages, "asad-1", recall=1.0, report_path=tmp_path / "t.json")

    model = AutoModelForSequenceClassification.from_pretrained(folder)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    predicted, _ = predict_labels(model, tokenizer, messages["text"].tolist())
    is_negative = messages["label"] == "negative"
    assert (pd.Series(predicted)[is_negative] == "negative").all()
    assert evaluate(messages["label"], predicted)["macro_f1"] == report["macro_f1"]
    assert report["negative_recall"] == 1.0
    assert b"\r" not in (folder / "config.json").read_bytes()
    after = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    assert after.pop("negative_threshold") == report["params"]["negative_threshold"]
    assert after == before


def test_choosing_the_threshold_twice_gives_the_same_answer(messages, config, tmp_path):
    run(replace(config, epochs=1), messages, tmp_path / "run")
    choose = lambda: set_threshold(  # noqa: E731
        tmp_path / "run" / "model", messages, "asad-1", recall=0.5, report_path=tmp_path / "t.json"
    )

    assert choose() == choose()
