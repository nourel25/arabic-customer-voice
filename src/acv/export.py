"""Turn a trained PyTorch model into the ONNX folder that the API loads.

Run with: python -m acv.export <trained model folder> <target folder> [--quantize]
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from acv.predictor import CONFIG_FILE, MODEL_FILE, TOKENIZER_FILE
from acv.train import MAX_LENGTH

OPSET = 18


class _OnlyLogits(torch.nn.Module):
    """The API sends two inputs and needs one output."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_model(
    model_dir: Path, target: Path, version: str | None = None, quantize: bool = False
) -> Path:
    """Write the model, its tokenizer and its settings. `quantize` stores weights in 8 bits."""
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        full = Path(folder) / MODEL_FILE
        _write_onnx(model, full)
        if quantize:
            # One scale per column. One for the whole matrix changed 8 of 97 answers, this one 2.
            quantize_dynamic(
                full, target / MODEL_FILE, weight_type=QuantType.QInt8, per_channel=True
            )
        else:
            shutil.copyfile(full, target / MODEL_FILE)
    tokenizer.backend_tokenizer.save(str(target / TOKENIZER_FILE))
    config = {
        "version": version or Path(model_dir).name,
        "labels": [model.config.id2label[i] for i in range(model.config.num_labels)],
        "negative_threshold": getattr(model.config, "negative_threshold", None),
        "max_length": MAX_LENGTH,
        "pad_id": tokenizer.pad_token_id,
        "pad_token": tokenizer.pad_token,
        "weights": "8-bit" if quantize else "32-bit",
    }
    text = json.dumps(config, indent=2, ensure_ascii=False)
    (target / CONFIG_FILE).write_text(text + "\n", encoding="utf-8", newline="\n")
    return target


def _write_onnx(model, path: Path) -> None:
    # Two rows of different lengths, so neither size is taken for a fixed one.
    ids = torch.ones(2, 7, dtype=torch.long)
    size = {0: torch.export.Dim("messages"), 1: torch.export.Dim("tokens", max=MAX_LENGTH)}
    torch.onnx.export(
        _OnlyLogits(model),
        (ids, torch.ones_like(ids)),
        path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={"input_ids": size, "attention_mask": size},
        opset_version=OPSET,
        external_data=False,
        dynamo=True,
        verbose=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()
    export_model(args.model_dir, args.target, args.version, args.quantize)
    size = (args.target / MODEL_FILE).stat().st_size / 1e6
    print(f"{args.target / MODEL_FILE}: {size:.0f} MB")


if __name__ == "__main__":
    main()
