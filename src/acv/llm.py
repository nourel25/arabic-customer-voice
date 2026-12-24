"""Classify messages with an open LLM, as a strong opponent for our model.

The LLM does not write free text. We read how likely each label is as its next word,
so every message gets a valid label from a single step.
"""

import copy
from collections import defaultdict
from collections.abc import Sequence
from os.path import commonprefix

import numpy as np
import pandas as pd
import torch

from acv.evaluate import LABELS

INSTRUCTIONS = """\
Classify the sentiment of an Arabic message. It may be in any dialect.

- negative: the writer expresses a bad feeling or opinion, such as a complaint, anger, \
sadness, disappointment or sarcasm.
- positive: the writer expresses a good feeling or opinion, such as thanks, praise, joy, \
love or excitement.
- neutral: no clear feeling, such as news, a question, a request, an advertisement or a \
plain statement.

USER, URL, NUM and EMAIL replace personal data. Answer with one word only: negative, \
neutral or positive."""

# The same rules a person follows in our labelling sheet, with the same examples.
CUSTOMER_INSTRUCTIONS = """\
Classify an Arabic message that a customer wrote to a company or a public service. It may be \
in any dialect.

- negative: the customer has a problem, is upset, or criticises something. This includes polite \
and calm complaints, asking for help with something that does not work, and sarcasm.
- neutral: a question, a request, a suggestion or information, without a problem and without \
an opinion. Greetings and thanks said only out of courtesy do not change this.
- positive: thanks, praise or satisfaction.

If a message has both praise and a complaint, choose the stronger one. If they are equal, \
choose negative. Judge only what is written, and do not guess what happened before.

USER, URL, NUM and EMAIL replace personal data. Answer with one word only: negative, \
neutral or positive."""
CUSTOMER_EXAMPLES = pd.DataFrame(
    [
        ("لو سمحتم طلبي متأخر من امبارح، ممكن تتابعوه؟", "negative"),
        ("السلام عليكم، إيه مواعيد الفرع يوم الجمعة؟ وشكراً", "neutral"),
        ("ياريت تضيفوا الدفع بالتقسيط", "neutral"),
        ("التطبيق سهل والتوصيل سريع", "positive"),
        ("ما شاء الله، ساعتين انتظار بس!", "negative"),
    ],
    columns=["text", "label"],
)


def choose_examples(train_data: pd.DataFrame, per_label: int = 4, seed: int = 1) -> pd.DataFrame:
    """Pick the same random training messages every time, equally from each label, mixed."""
    pool = train_data.drop_duplicates("text").sort_values("text")
    pool = pool[pool["text"].str.split().str.len().between(5, 30)]
    chosen = pool.groupby("label").sample(per_label, random_state=seed)
    return chosen.sample(frac=1, random_state=seed)


def build_prompt(text: str, examples: pd.DataFrame, instructions: str = INSTRUCTIONS) -> str:
    """Instructions, then the examples, then the message, so only the end ever changes."""
    parts = [instructions]
    if len(examples):
        parts.append("Examples:")
        parts += [f"Message: {row.text}\nLabel: {row.label}" for row in examples.itertuples()]
    parts.append(f"Message: {text}\nLabel:")
    return "\n\n".join(parts)


def label_probabilities(
    model,
    tokenizer,
    prompts: Sequence[str],
    batch_size: int = 16,
    answer_prefix: str = "",
    **template_options,
) -> np.ndarray:
    """Probability of each label (in LABELS order) as the next word after every prompt.

    Rows do not add up to 1: the rest is how much the model wanted to say something else.
    """
    label_ids = _label_ids(tokenizer)
    tokens = [
        _tokenize_chat(tokenizer, prompt, answer_prefix, template_options) for prompt in prompts
    ]
    # The instructions and examples are the same every time, so the model reads them once.
    shared = min(len(commonprefix(tokens)), min(len(t) for t in tokens) - 1)
    # Only equal lengths go together. Padding could change the result in some models.
    by_length = defaultdict(list)
    for i, prompt_tokens in enumerate(tokens):
        by_length[len(prompt_tokens)].append(i)

    probabilities = np.zeros((len(prompts), len(LABELS)))
    with torch.inference_mode():
        start = torch.tensor([tokens[0][:shared]], device=model.device)
        cache = model(start, use_cache=True, logits_to_keep=1).past_key_values if shared else None
        for same_length in by_length.values():
            for first in range(0, len(same_length), batch_size):
                batch = same_length[first : first + batch_size]
                batch_cache = copy.deepcopy(cache)
                if batch_cache is not None:
                    # Copies row 0 once per message. Unlike other ways, every layer type has it.
                    batch_cache.reorder_cache(torch.zeros(len(batch), dtype=torch.long))
                rest = torch.tensor([tokens[i][shared:] for i in batch], device=model.device)
                logits = model(rest, past_key_values=batch_cache, logits_to_keep=1).logits[:, -1]
                probabilities[batch] = logits.float().softmax(-1)[:, label_ids].cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("The model returned numbers that are not finite")
    return probabilities


def cost_per_1000(messages_per_second: float, gpus: int, gpu_hour_price: float) -> float:
    """Price of classifying 1,000 messages on rented GPUs that are kept busy."""
    return 1000 / messages_per_second / 3600 * gpus * gpu_hour_price


def _label_ids(tokenizer) -> list[int]:
    ids = []
    for label in LABELS:
        tokens = tokenizer(label, add_special_tokens=False)["input_ids"]
        if len(tokens) != 1 or tokens[0] == tokenizer.unk_token_id:
            raise ValueError(f"'{label}' is not a single token for this model")
        ids += tokens
    return ids


def _tokenize_chat(tokenizer, prompt: str, answer_prefix: str, options: dict) -> list[int]:
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **options
    )
    return tokenizer(chat + answer_prefix, add_special_tokens=False)["input_ids"]
