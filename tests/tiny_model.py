"""A real but tiny model with random weights. Tests and CI use it instead of the trained one."""

import argparse
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from acv.export import export_model

WORDS = "خدمة سيئة ممتازة شكرا متى يفتح الفرع الطلب ماوصلش لسه USER NUM جدا".split()
# Not the order of LABELS, so a mix-up between the two would show.
LABEL_ORDER = {0: "positive", 1: "negative", 2: "neutral"}


def save_tiny_model(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    vocab = folder / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]), "utf-8")
    BertTokenizerFast(str(vocab), strip_accents=False).save_pretrained(folder)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=5 + len(WORDS),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        initializer_range=0.5,
        id2label=LABEL_ORDER,
        label2id={label: i for i, label in LABEL_ORDER.items()},
    )
    config.negative_threshold = 0.2
    BertForSequenceClassification(config).save_pretrained(folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="folder for the exported model")
    target = parser.parse_args().target
    export_model(save_tiny_model(target.with_name(target.name + "-trained")), target, "tiny")
