import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from acv.evaluate import LABELS
from acv.llm import (
    CUSTOMER_EXAMPLES,
    build_prompt,
    choose_examples,
    cost_per_1000,
    label_probabilities,
)

TEMPLATE = "{% for m in messages %}<s> {{ m.content }} {% endfor %}<answer>"
MESSAGES = ["الخدمة سيئة", "شكرا", "متى يفتح الفرع اليوم", "وصل", "الطلب ما وصل", "ممتاز جدا"]


@pytest.fixture
def train_data():
    rows = [(f"رسالة رقم {i} من العميل هنا", LABELS[i % 3]) for i in range(60)]
    return pd.DataFrame(rows, columns=["text", "label"])


def make_tokenizer(known_words):
    vocab = {word: i for i, word in enumerate(["[UNK]", "<s>", "<answer>", *known_words])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    fast.chat_template = TEMPLATE
    return fast


@pytest.fixture
def tokenizer(train_data):
    prompts = [build_prompt(text, choose_examples(train_data)) for text in MESSAGES]
    return make_tokenizer(sorted({word for p in prompts for word in p.split()} | set(LABELS)))


@pytest.fixture
def model(tokenizer):
    torch.manual_seed(0)
    size = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2}
    heads = {"num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 2048}
    config = LlamaConfig(vocab_size=len(tokenizer), initializer_range=0.1, **size, **heads)
    return LlamaForCausalLM(config).eval()


def test_examples_are_balanced_and_always_the_same(train_data):
    first = choose_examples(train_data, per_label=4)
    second = choose_examples(train_data.sample(frac=1, random_state=3), per_label=4)

    assert first["label"].value_counts().to_dict() == {label: 4 for label in LABELS}
    assert first["text"].tolist() == second["text"].tolist()
    assert first["text"].is_unique


def test_prompt_shows_the_examples_then_the_message(train_data):
    examples = choose_examples(train_data, per_label=1)

    prompt = build_prompt("وين طلبي", examples)

    assert all(f"{row.text}\nLabel: {row.label}" in prompt for row in examples.itertuples())
    assert prompt.endswith("Message: وين طلبي\nLabel:")


def test_prompt_without_examples_has_no_examples_section(train_data):
    assert "Examples" not in build_prompt("وين طلبي", train_data.head(0))


@pytest.mark.parametrize("batch_size", [1, 4])
def test_batching_gives_the_same_probabilities_as_one_message_at_a_time(
    model, tokenizer, train_data, batch_size
):
    prompts = [build_prompt(text, choose_examples(train_data)) for text in MESSAGES]

    actual = label_probabilities(model, tokenizer, prompts, batch_size=batch_size)

    expected = []
    for prompt in prompts:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False)
        ids = tokenizer(chat, return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.inference_mode():
            probabilities = model(ids).logits[0, -1].softmax(-1)
        expected.append([probabilities[tokenizer.vocab[label]].item() for label in LABELS])
    assert len({tuple(np.round(row, 6)) for row in expected}) == len(MESSAGES)
    np.testing.assert_allclose(actual, expected, rtol=1e-3)


def test_refuses_a_tokenizer_that_splits_a_label(model, train_data):
    tokenizer = make_tokenizer(["negative", "neutral"])

    with pytest.raises(ValueError, match="positive"):
        label_probabilities(model, tokenizer, [build_prompt("شكرا", train_data.head(0))])


def test_refuses_broken_numbers_from_the_model(model, tokenizer, train_data):
    """Half precision can overflow; a silent NaN would look like a real prediction."""
    torch.nn.init.constant_(model.lm_head.weight, float("nan"))

    with pytest.raises(ValueError, match="not finite"):
        label_probabilities(model, tokenizer, [build_prompt("شكرا", train_data.head(0))])


def test_cost_counts_every_gpu_in_use():
    # 10 messages a second is 100 seconds per 1,000 messages, on two GPUs at $0.36 an hour.
    assert cost_per_1000(messages_per_second=10, gpus=2, gpu_hour_price=0.36) == pytest.approx(0.02)


def test_prompt_can_use_other_instructions():
    examples = pd.DataFrame({"text": ["شكرا"], "label": ["positive"]})

    prompt = build_prompt("وين طلبي؟", examples, instructions="Follow these rules.")

    assert prompt.startswith("Follow these rules.\n\nExamples:")
    assert prompt.endswith("Message: وين طلبي؟\nLabel:")


def test_customer_examples_cover_every_label_and_the_polite_complaint():
    assert set(CUSTOMER_EXAMPLES["label"]) == set(LABELS)
    polite = CUSTOMER_EXAMPLES[CUSTOMER_EXAMPLES["text"].str.contains("لو سمحتم")]
    assert polite["label"].tolist() == ["negative"]
