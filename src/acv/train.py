"""Fine-tune a BERT-style model on ASAD and score it on validation.

A run can stop at any moment (Kaggle sessions do) and continue from its last
finished epoch, ending with exactly the same model.
"""

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from acv.decision import decide
from acv.evaluate import LABELS, evaluate, save_report

MAX_LENGTH = 64  # 99.9% of ASAD messages are shorter than 50 tokens


@dataclass(frozen=True)
class TrainConfig:
    model: str
    revision: str = "main"
    learning_rate: float = 2e-5
    epochs: int = 4
    batch_size: int = 32
    warmup_fraction: float = 0.1
    weight_decay: float = 0.01
    seed: int = 0


def train(
    config: TrainConfig,
    train_data: pd.DataFrame,
    validation: pd.DataFrame,
    data_version: str,
    output_dir: Path,
    log: Callable[[dict], None] = print,
) -> dict:
    """Train, keep the epoch with the best validation Macro-F1, and return its report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    checkpoint_path = output_dir / "checkpoint.pt"
    run_id = {**asdict(config), "data_version": data_version}

    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        _require_same_run(run_id, {**report["params"], "data_version": report["data_version"]})
        return report

    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model,
        revision=config.revision,
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    model = model.float().to(device)  # mixed precision needs full-precision weights

    texts = train_data["text"].tolist()
    targets = torch.tensor([LABELS.index(label) for label in train_data["label"]])
    steps_per_epoch = -(-len(texts) // config.batch_size)
    optimizer = _optimizer(model, config)
    scheduler = _warmup_then_decay(optimizer, config, steps_per_epoch * config.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    parts = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "scaler": scaler}

    history: list[dict] = []
    if checkpoint_path.exists():
        history = _load_checkpoint(checkpoint_path, run_id, parts)

    for epoch in range(len(history) + 1, config.epochs + 1):
        start = time.perf_counter()
        model.train()
        order = torch.randperm(
            len(texts), generator=torch.Generator().manual_seed(config.seed * 1000 + epoch)
        )
        total_loss = 0.0
        for batch in order.split(config.batch_size):
            inputs = _tokenize(tokenizer, [texts[i] for i in batch]).to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = cross_entropy(model(**inputs).logits, targets[batch].to(device))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * len(batch)

        predicted, confidence = predict_labels(model, tokenizer, validation["text"].tolist())
        scores = evaluate(validation["label"], predicted)
        is_best = scores["macro_f1"] > max((e["macro_f1"] for e in history), default=-1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(texts),
                "macro_f1": scores["macro_f1"],
                "f1_per_class": scores["f1_per_class"],
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
        if is_best:
            model.save_pretrained(output_dir / "model")
            tokenizer.save_pretrained(output_dir / "model")
            validation[["id", "label"]].assign(
                predicted=predicted, confidence=confidence
            ).to_parquet(output_dir / "validation_predictions.parquet", index=False)
        _save_checkpoint(checkpoint_path, run_id, parts, history)
        log(history[-1])

    best = pd.read_parquet(output_dir / "validation_predictions.parquet")
    report = save_report(
        report_path,
        model=config.model,
        split="validation",
        data_version=data_version,
        y_true=best["label"].tolist(),
        y_pred=best["predicted"].tolist(),
        params=asdict(config),
        history=history,
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
    )
    checkpoint_path.unlink()
    return report


def predict_labels(
    model, tokenizer, texts: Sequence[str], batch_size: int = 64, max_length: int = MAX_LENGTH
) -> tuple[list[str], np.ndarray]:
    """Return the label and its probability for every text, using the model's threshold if set."""
    probabilities = predict_probabilities(model, tokenizer, texts, batch_size, max_length)
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return decide(probabilities, names, getattr(model.config, "negative_threshold", None))


def predict_probabilities(
    model, tokenizer, texts: Sequence[str], batch_size: int = 64, max_length: int = MAX_LENGTH
) -> np.ndarray:
    """Return one row per text and one column per label, in the model's own label order."""
    model.eval()
    probabilities = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    # Similar lengths together, so short messages do not wait for long ones.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            inputs = _tokenize(tokenizer, [texts[i] for i in batch], max_length).to(model.device)
            probabilities[batch] = model(**inputs).logits.float().softmax(-1).cpu().numpy()
    return probabilities


def _tokenize(tokenizer, texts: list[str], max_length: int = MAX_LENGTH):
    return tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )


def _optimizer(model, config: TrainConfig) -> torch.optim.Optimizer:
    # Weight decay is for weight matrices, not for biases and layer norms.
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def _warmup_then_decay(optimizer, config: TrainConfig, total_steps: int):
    """Raise the learning rate gradually, then lower it in a straight line to zero."""
    warmup = max(1, int(total_steps * config.warmup_fraction))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _require_same_run(expected: dict, saved: dict) -> None:
    if expected != saved:
        raise ValueError(f"This folder holds a run with different settings: {saved}")


def _save_checkpoint(path: Path, run_id: dict, parts: dict, history: list[dict]) -> None:
    state = {name: part.state_dict() for name, part in parts.items()}
    random_state = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}
    # Write next to it, then swap: a cut in the middle never ruins the last good one.
    temporary = path.with_suffix(".tmp")
    torch.save({**state, "run_id": run_id, "history": history, "random": random_state}, temporary)
    os.replace(temporary, path)


def _load_checkpoint(path: Path, run_id: dict, parts: dict) -> list[dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _require_same_run(run_id, checkpoint["run_id"])
    for name, part in parts.items():
        part.load_state_dict(checkpoint[name])
    torch.set_rng_state(checkpoint["random"]["cpu"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["random"]["cuda"])
    return checkpoint["history"]
