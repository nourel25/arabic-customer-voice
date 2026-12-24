"""Build the Kaggle notebooks from the package code, so there is only one copy to maintain.

Run with: python scripts/build_notebook.py
"""

import json
from pathlib import Path

from acv.final import FINE_TUNED

ROOT = Path(__file__).resolve().parents[1]

TRAIN_INTRO = """\
# Fine-tune sentiment models on ASAD

Trains MARBERTv2 and CAMeLBERT-Mix, then compares them on the validation split.
The test split is never opened here.

- **Built from the repository** by `scripts/build_notebook.py`. Change the code
  there, not in this notebook.
- **Settings needed:** a T4 GPU, and internet on.
- **If the session stops:** run it again and it continues from the last finished
  epoch. For a new session, attach the previous output as input first."""

SETTINGS = """\
import json
import os
import shutil
import sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
# OUTPUT is kept after the session. WORK is temporary: tweet text must not be kept.
OUTPUT = Path(os.environ.get("ACV_OUTPUT", "/kaggle/working" if ON_KAGGLE else "output")).resolve()
PREVIOUS = Path(os.environ.get("ACV_PREVIOUS", "/kaggle/input"))
WORK = Path(os.environ.get("ACV_WORK", "/kaggle/temp" if ON_KAGGLE else "work")).resolve()
SMOKE_MODEL = os.environ.get("ACV_SMOKE_MODEL")  # a tiny model, to test this notebook quickly

(WORK / "src" / "acv").mkdir(parents=True, exist_ok=True)
(OUTPUT / "runs").mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
sys.path.insert(0, str(WORK / "src"))"""

ENVIRONMENT = """\
import torch
import transformers

print("torch", torch.__version__, "| transformers", transformers.__version__)
if SMOKE_MODEL is None:
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU. Turn on the T4 GPU in the notebook settings.")
    torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")  # fails early if unusable
    print("GPU:", torch.cuda.get_device_name())"""

DATA = """\
from acv import data

data.main()
version = json.loads(data.MANIFEST_FILE.read_text())["version"]
if version != EXPECTED_DATA_VERSION:
    raise RuntimeError(f"Built {version}, but the baselines used {EXPECTED_DATA_VERSION}")
train_data, validation = data.load_split("train"), data.load_split("validation")"""

RESUME = """\
# Continue from an earlier session, if its output was attached as input.
for folder in sorted(PREVIOUS.glob("**/runs")):
    print("Continuing from", folder)
    shutil.copytree(folder, OUTPUT / "runs", dirs_exist_ok=True)"""

MODELS = """\
MODELS = {
    "marbertv2": {
        "model": "UBC-NLP/MARBERTv2",
        "revision": "fe88db9db8ccdb0c4e1627495f405c44a5f89066",
    },
    "camelbert-mix": {
        "model": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
        "revision": "9be352797bdf28a9ae21e2ae582aaaca7abdb22d",
    },
}"""

SHOW = """\
def show(epoch):
    print(
        f"  epoch {epoch['epoch']}: loss {epoch['train_loss']:.3f}, "
        f"Macro-F1 {epoch['macro_f1']:.4f}, {epoch['seconds']}s",
        flush=True,
    )"""

RUNS = (
    """\
from acv.train import TrainConfig, train

"""
    + MODELS
    + """
LEARNING_RATES = [2e-5, 5e-5]
SEEDS = [0, 1, 2]
EPOCHS = 4

if SMOKE_MODEL:
    MODELS = {name: {"model": SMOKE_MODEL} for name in MODELS}
    SEEDS, EPOCHS = [0, 1], 2
    train_data = train_data.sample(300, random_state=0)
    validation = validation.sample(150, random_state=0)


"""
    + SHOW
    + """


def run(name, learning_rate, seed):
    folder = f"{name}-lr{learning_rate:g}-seed{seed}"
    print(folder, flush=True)
    config = TrainConfig(**MODELS[name], learning_rate=learning_rate, epochs=EPOCHS, seed=seed)
    report = train(config, train_data, validation, version, OUTPUT / "runs" / folder, log=show)
    torch.cuda.empty_cache()
    return {
        "name": name,
        "learning_rate": learning_rate,
        "seed": seed,
        "folder": folder,
        "macro_f1": report["macro_f1"],
        **{f"f1_{label}": score for label, score in report["f1_per_class"].items()},
    }"""
)

SEARCH = """\
import pandas as pd

# 1. Find the better learning rate for each model.
results = pd.DataFrame([run(name, lr, SEEDS[0]) for name in MODELS for lr in LEARNING_RATES])
best = results.loc[results.groupby("name")["macro_f1"].idxmax()].set_index("name")

# 2. Repeat it with other seeds, to see how much of the score is luck.
repeats = [run(name, best.loc[name, "learning_rate"], s) for name in MODELS for s in SEEDS[1:]]
results = pd.concat([results, pd.DataFrame(repeats)], ignore_index=True)
results.drop(columns=["name", "learning_rate", "seed"]).round(4)"""

COMPARE = """\
chosen = results[results["learning_rate"] == results["name"].map(best["learning_rate"])]
comparison = chosen.groupby("name")["macro_f1"].agg(["mean", "std", "min", "max"]).round(4)
print("To beat, TF-IDF + logistic regression:", round(TFIDF_MACRO_F1, 4))
comparison"""

EXPORT = """\
# Keep the weights of the best run of each model. The others keep only their reports.
keep = chosen.loc[chosen.groupby("name")["macro_f1"].idxmax()].set_index("name")["folder"]
for folder in results["folder"]:
    if folder not in set(keep):
        shutil.rmtree(OUTPUT / "runs" / folder / "model", ignore_errors=True)

results.to_csv(OUTPUT / "results.csv", index=False)
(OUTPUT / "best.json").write_text(json.dumps(keep.to_dict(), indent=2))
print(json.dumps(keep.to_dict(), indent=2))"""


LLM_INTRO = """\
# Compare open LLMs on ASAD

Classifies validation messages with Jais-3-7B and Qwen3.8-27B (4-bit), with and
without examples in the prompt. The test split is never opened here.

- **Built from the repository** by `scripts/build_notebook.py`. Change the code
  there, not in this notebook.
- **Settings needed:** two T4 GPUs, and internet on.
- **Runs code from a model repository:** Jais-3 is not part of `transformers`, so its
  own model code is used, at a fixed revision that was read first."""

LLM_SETUP = """\
if SMOKE_MODEL is None:
    os.environ["HF_HOME"] = str(WORK / "hf")  # about 40 GB in total, so never in OUTPUT
    %pip install -q -U bitsandbytes accelerate openpyxl
print("Free disk:", shutil.disk_usage(WORK).free // 10**9, "GB")"""

LLM_MODELS = """\
import gc
import time

from transformers import AutoModelForCausalLM, AutoTokenizer

from acv.evaluate import LABELS
from acv.llm import build_prompt, label_probabilities

T4_HOUR_PRICE = 0.40  # US dollars for one T4 on Hugging Face, checked on 2026-12-23
LLMS = {
    "jais-3-7b": {
        "model": "inception42/Jais-3-7B",
        "revision": "8dcd83ac9a089addab16c2b29f4ed3f57ed6a558",
        "load": {"dtype": torch.float16, "trust_remote_code": True},
        # Its shortest thinking mode, closed at once, is its own format for "no thinking".
        "chat": {"reasoning_effort": "low", "answer_prefix": "</ifm|think_faster>"},
    },
    "qwen3.8-27b-4bit": {
        "model": "unsloth/Qwen3.8-27B-unsloth-bnb-4bit",
        "revision": "8aa5f05d26b7205477066e1449e0af13f762a299",
        "load": {},
        "chat": {"enable_thinking": False},
    },
}
if SMOKE_MODEL:
    qwen = LLMS["qwen3.8-27b-4bit"]
    LLMS = {name: {**qwen, "model": SMOKE_MODEL, "revision": "main"} for name in LLMS}


def load(llm):
    source = {"pretrained_model_name_or_path": llm["model"], "revision": llm["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(**source)
    model, info = AutoModelForCausalLM.from_pretrained(
        **source, **llm["load"], device_map="auto", output_loading_info=True
    )
    # Weights that are missing are filled with random numbers, which would ruin the comparison.
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"Not loaded: {info['missing_keys']} {info['mismatched_keys']}")
    return model.eval(), tokenizer"""

LLM_MEASURE = """\
import pandas as pd

from acv.evaluate import save_report
from acv.llm import choose_examples, cost_per_1000

TRIAL, SELECTION = 100, 1000  # first check the speed, then compare prompts on more messages
MAX_MINUTES = 20  # skip the larger run if it would take longer than this
if SMOKE_MODEL:
    TRIAL, SELECTION = 20, 40

messages = validation.sample(SELECTION, random_state=0)
PROMPTS = {"no-examples": train_data.head(0), "12-examples": choose_examples(train_data)}
(OUTPUT / "llm").mkdir(exist_ok=True)


def measure(name, llm, model, tokenizer, prompt_name, sample):
    prompts = [build_prompt(text, PROMPTS[prompt_name]) for text in sample["text"]]
    label_probabilities(model, tokenizer, prompts[:4], **llm["chat"])  # warm up, not timed
    start = time.perf_counter()
    probabilities = label_probabilities(model, tokenizer, prompts, **llm["chat"])
    speed = len(sample) / (time.perf_counter() - start)

    predicted = [LABELS[i] for i in probabilities.argmax(axis=1)]
    run = f"{name}-{prompt_name}-{len(sample)}"
    sample[["id", "label"]].assign(
        predicted=predicted, **dict(zip(LABELS, probabilities.T, strict=True))
    ).to_parquet(OUTPUT / "llm" / f"{run}.parquet", index=False)
    gpus = len(set(getattr(model, "hf_device_map", {"": 0}).values()))
    report = save_report(
        OUTPUT / "llm" / f"{run}.json",
        model=llm["model"],
        split="validation",
        data_version=version,
        y_true=sample["label"].tolist(),
        y_pred=predicted,
        params={"revision": llm["revision"], "prompt": prompt_name, **llm["chat"]},
        messages_per_second=speed,
        gpus=gpus,
        usd_per_1000=cost_per_1000(speed, gpus, T4_HOUR_PRICE),
        # Near 1 means the model wanted to answer with one of our labels anyway.
        answered_with_a_label=float(probabilities.sum(axis=1).mean()),
    )
    columns = ["macro_f1", "messages_per_second", "gpus", "usd_per_1000", "answered_with_a_label"]
    row = {"run": run, **{column: report[column] for column in columns}}
    print(row, flush=True)
    return row"""

LLM_RUN = """\
rows = []
for name, llm in LLMS.items():
    start = time.perf_counter()
    model, tokenizer = load(llm)
    print(name, f"loaded in {time.perf_counter() - start:.0f}s", flush=True)
    for prompt_name in PROMPTS:
        rows.append(measure(name, llm, model, tokenizer, prompt_name, messages.head(TRIAL)))
        minutes = SELECTION / rows[-1]["messages_per_second"] / 60
        if minutes <= MAX_MINUTES:
            rows.append(measure(name, llm, model, tokenizer, prompt_name, messages))
        else:
            print(f"Skipped {SELECTION} messages: about {minutes:.0f} minutes", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(WORK / "hf", ignore_errors=True)  # room for the next model

pd.DataFrame(rows).to_csv(OUTPUT / "llm_results.csv", index=False)
pd.DataFrame(rows).round(4)"""


FINAL_INTRO = """\
# Final evaluation

Runs every model once on the test split and on 400 customer messages, all on the same
machine. It writes probabilities and speed only: no message text, and no scores. The
scores are computed later by `python -m acv.final`, where the labels are.

- **Built from the repository** by `scripts/build_notebook.py`. Change the code
  there, not in this notebook.
- **Settings needed:** two T4 GPUs, internet on, and the output of both training
  notebooks attached as input.
- **Runs code from a model repository:** Jais-3 is not part of `transformers`, so its
  own model code is used, at a fixed revision that was read first."""

FINAL_DATA = """\
from acv import customers

if SMOKE_MODEL:  # the test split stays closed when this notebook is only being tested
    test = validation.sample(40, random_state=1)
    validation = validation.sample(60, random_state=2)
else:
    test = data.load_split("test", final_evaluation=True)
SETS = {"validation": validation, "test": test, "customers": customers.load_messages()}
SETS = {name: rows[["id", "text"]] for name, rows in SETS.items()}
print({name: len(rows) for name, rows in SETS.items()})"""

FINAL_SAVE = """\
from acv.llm import choose_examples, cost_per_1000

(OUTPUT / "final").mkdir(exist_ok=True)
speed = {}


def run_model(name, classify, sets, gpus, save=True):
    \"\"\"classify(texts) returns one column per label, in LABELS order.\"\"\"
    classify(SETS["test"]["text"].tolist()[:64])  # warm up, not timed
    for dataset in sets:
        rows = SETS[dataset]
        start = time.perf_counter()
        probabilities = classify(rows["text"].tolist())
        seconds = time.perf_counter() - start
        if save:
            rows[["id"]].assign(**dict(zip(LABELS, probabilities.T, strict=True))).to_parquet(
                OUTPUT / "final" / f"{name}-{dataset}.parquet", index=False
            )
        if dataset == "test":
            rate = len(rows) / seconds
            speed[name] = {
                "messages_per_second": rate,
                "gpus": gpus,
                "usd_per_1000": cost_per_1000(rate, gpus, T4_HOUR_PRICE) if gpus else None,
            }
            print(name, speed[name], flush=True)
    speed["machine"] = {"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    speed["machine"]["cpus"] = os.cpu_count()
    (OUTPUT / "final" / "speed.json").write_text(json.dumps(speed, indent=2))"""

FINAL_FAST = """\
from transformers import AutoModelForSequenceClassification

from acv.baselines import CAMELBERT, strip_mask_tokens, tune_tfidf
from acv.train import predict_probabilities

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def classifier(source, revision=None, **options):
    model = AutoModelForSequenceClassification.from_pretrained(source, revision=revision)
    model = model.float().to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    order = [model.config.label2id[label] for label in LABELS]
    return lambda texts: predict_probabilities(model, tokenizer, texts, **options)[:, order]


for name, folder in FINE_TUNED.items():
    [path] = PREVIOUS.glob(f"**/runs/{folder}/model")
    run_model(name, classifier(path), SETS, gpus=1)



def run_ready_made():
    classify = classifier(CAMELBERT["model"], CAMELBERT["revision"], max_length=128)

    def without_masks(texts):
        return classify([strip_mask_tokens(text) for text in texts])

    run_model("camelbert-ready-made", without_masks, SETS, gpus=1)


run_ready_made()
gc.collect()  # the LLMs need all of the GPU memory
torch.cuda.empty_cache()

# Only for its speed on this machine. Its scores come from the saved model, because training
# it again moves Macro-F1 by about 0.002.
tfidf, trials = tune_tfidf(train_data, data.load_split("validation"), [TFIDF_SETTING])
print("TF-IDF trained again:", round(trials[0]["macro_f1"], 4), "saved:", TFIDF_MACRO_F1)
run_model("tfidf", tfidf.predict_proba, ["test"], gpus=0, save=False)"""

FINAL_LLM = """\
from acv.llm import CUSTOMER_EXAMPLES, CUSTOMER_INSTRUCTIONS, INSTRUCTIONS

# For tweets, the better prompt of each model on validation. For customers, the same rules
# and examples that the person followed.
EXAMPLES = {"jais-3-7b": train_data.head(0), "qwen3.8-27b-4bit": choose_examples(train_data)}



def run_llm(name, llm):
    start = time.perf_counter()
    model, tokenizer = load(llm)
    print(name, f"loaded in {time.perf_counter() - start:.0f}s", flush=True)

    def classify_with(examples, instructions):
        def classify(texts):
            prompts = [build_prompt(text, examples, instructions) for text in texts]
            return label_probabilities(model, tokenizer, prompts, **llm["chat"])

        return classify

    gpus = len(set(getattr(model, "hf_device_map", {"": 0}).values()))
    run_model(name, classify_with(EXAMPLES[name], INSTRUCTIONS), ["test"], gpus)
    customer_rules = classify_with(CUSTOMER_EXAMPLES, CUSTOMER_INSTRUCTIONS)
    run_model(name, customer_rules, ["customers"], gpus)


for name, llm in LLMS.items():
    run_llm(name, llm)
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(WORK / "hf", ignore_errors=True)  # room for the next model"""


CUSTOMER_DATA = """\
import pandas as pd

from acv import customer_data, customers

# Labels from the review files, if a private dataset with them is attached.
for file in Path("/kaggle/input").rglob(customer_data.REVIEWED_FILE.name):
    customer_data.REVIEWED_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(file, customer_data.REVIEWED_FILE)
customer_data.main()
manifest = json.loads(customer_data.MANIFEST_FILE.read_text())
built = {name: manifest[name] for name in EXPECTED_CUSTOMER_DATA}
if built != EXPECTED_CUSTOMER_DATA:
    raise RuntimeError(f"Built {built}, not {EXPECTED_CUSTOMER_DATA}")
labelled = pd.read_parquet(customer_data.DATA_FILE)
tweets = pd.read_parquet(customer_data.TWEETS_FILE)
# Only the messages for choosing a model. The customer test stays closed.
_, tuning = customers.split_messages(customers.load_messages())"""

LABEL_INTRO = """\
# Label customer care tweets with two open LLMs

Our model needs calm customer questions to learn what is *not* a complaint. Jais-3-7B and
Qwen3.8-27B (4-bit) label 4,000 customer care tweets with the same rules a person follows
in our labelling sheet. A tweet is used later only when both give the same label.

They also label the messages kept for choosing a model, to measure how good they are. The
output holds message ids and probabilities, never text. No test message is used.

- **Built from the repository** by `scripts/build_notebook.py`. Change the code
  there, not in this notebook.
- **Settings needed:** two T4 GPUs, and internet on.
- **Runs code from a model repository:** Jais-3 is not part of `transformers`, so its
  own model code is used, at a fixed revision that was read first."""

LABEL_RUN = """\
from acv.llm import CUSTOMER_EXAMPLES, CUSTOMER_INSTRUCTIONS

if SMOKE_MODEL:
    tweets, tuning = tweets.head(40), tuning.head(20)
SETS = {"tuning": tuning[["id", "text"]], "tweets": tweets}
(OUTPUT / "labels").mkdir(exist_ok=True)


def label(name, llm):
    model, tokenizer = load(llm)
    for dataset, rows in SETS.items():
        start = time.perf_counter()
        prompts = [
            build_prompt(text, CUSTOMER_EXAMPLES, CUSTOMER_INSTRUCTIONS) for text in rows["text"]
        ]
        probabilities = label_probabilities(model, tokenizer, prompts, **llm["chat"])
        rows[["id"]].assign(**dict(zip(LABELS, probabilities.T, strict=True))).to_parquet(
            OUTPUT / "labels" / f"{name}-{dataset}.parquet", index=False
        )
        counts = pd.Series(probabilities.argmax(axis=1)).map(dict(enumerate(LABELS))).value_counts()
        minutes = (time.perf_counter() - start) / 60
        print(name, dataset, counts.to_dict(), f"{minutes:.1f} minutes", flush=True)


for name, llm in LLMS.items():
    label(name, llm)
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(WORK / "hf", ignore_errors=True)  # room for the next model"""

CUSTOMER_TRAIN_INTRO = """\
# Fine-tune the models on customer messages too

The first models learned from public tweets and miss calm complaints. Here they learn from
the same tweets plus customer messages, with the same settings, so only the data differs.

- **Two mixes:** `labelled` adds messages labelled by people or by a review rating, and
  `labelled-llm` also adds the tweets that two LLMs labelled the same way.
- **No test is used.** Both tests stay closed. The output holds probabilities for the
  validation split and for the messages kept for choosing a model, never text.
- **Built from the repository** by `scripts/build_notebook.py`. Change the code
  there, not in this notebook.
- **Settings needed:** a T4 GPU, internet on, and the output of the labelling notebook
  attached as input.
- **If the session stops:** run it again and it continues from the last finished
  epoch. For a new session, attach the previous output as input too."""

INSTALL_EXCEL = """\
if SMOKE_MODEL is None:
    %pip install -q openpyxl"""

MIXES = """\
import hashlib

files = sorted(PREVIOUS.glob("**/labels/*-tweets.parquet"))
if len(files) != 2:
    raise RuntimeError(f"Expected the labels of two LLMs, found {files}")
answers = [pd.read_parquet(file) for file in files]
if SMOKE_MODEL:
    tweets = tweets[tweets["id"].isin(answers[0]["id"])]
from_llms = customer_data.agreed_labels(tweets, answers)
print(f"Both LLMs agree on {len(from_llms)} of {len(tweets)} tweets")
print(from_llms["label"].value_counts().to_string())

parts = {"labelled": [train_data, labelled], "labelled-llm": [train_data, labelled, from_llms]}
TRAINING, VERSIONS = {}, {}
for mix, tables in parts.items():
    rows = pd.concat([table[["id", "text", "label"]] for table in tables], ignore_index=True)
    TRAINING[mix] = customer_data.mix_writing_styles(rows)
    content = TRAINING[mix].to_csv(index=False, lineterminator="\\n")
    VERSIONS[mix] = f"{mix}-{hashlib.sha256(content.encode()).hexdigest()[:12]}"
    print(VERSIONS[mix], len(rows), rows["label"].value_counts().to_dict())"""

CUSTOMER_RUNS = (
    """\
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from acv.evaluate import LABELS
from acv.train import TrainConfig, predict_probabilities, train

"""
    + MODELS
    + """
LEARNING_RATE = {"marbertv2": 5e-5, "camelbert-mix": 2e-5}  # the best ones from the first runs
SEEDS = [0, 1]
EPOCHS = 4

if SMOKE_MODEL:
    MODELS = {name: {"model": SMOKE_MODEL} for name in MODELS}
    SEEDS, EPOCHS = [0], 1
    TRAINING = {mix: rows.sample(300, random_state=0) for mix, rows in TRAINING.items()}
    validation = validation.sample(150, random_state=0)
(OUTPUT / "probabilities").mkdir(exist_ok=True)


"""
    + SHOW
    + """


def run(name, mix, seed):
    folder = f"{name}-{mix}-seed{seed}"
    print(folder, flush=True)
    config = TrainConfig(
        **MODELS[name], learning_rate=LEARNING_RATE[name], epochs=EPOCHS, seed=seed
    )
    output = OUTPUT / "runs" / folder
    report = train(config, TRAINING[mix], validation, VERSIONS[mix], output, log=show)

    model = AutoModelForSequenceClassification.from_pretrained(output / "model")
    model = model.float().to("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(output / "model")
    order = [model.config.label2id[label] for label in LABELS]
    for dataset, rows in {"validation": validation, "tuning": tuning}.items():
        probabilities = predict_probabilities(model, tokenizer, rows["text"].tolist())[:, order]
        rows[["id"]].assign(**dict(zip(LABELS, probabilities.T, strict=True))).to_parquet(
            OUTPUT / "probabilities" / f"{folder}-{dataset}.parquet", index=False
        )
    del model
    torch.cuda.empty_cache()
    return {"model": name, "mix": mix, "seed": seed, "macro_f1": report["macro_f1"]}


results = pd.DataFrame(
    [run(name, mix, seed) for seed in SEEDS for mix in TRAINING for name in MODELS]
)
results.to_csv(OUTPUT / "results.csv", index=False)
results.round(4)"""
)


def build() -> dict[str, str]:
    """Return the content of every notebook, by its path."""
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    tfidf = json.loads((ROOT / "reports" / "baselines" / "tfidf.json").read_text(encoding="utf-8"))
    if tfidf["data_version"] != manifest["version"]:
        raise ValueError("The TF-IDF report was made with another data version. Run it again.")
    constants = (
        f'EXPECTED_DATA_VERSION = "{manifest["version"]}"\nTFIDF_MACRO_F1 = {tfidf["macro_f1"]}'
    )
    train = [
        *_start(TRAIN_INTRO, constants, ["decision", "train"]),
        *(_cell("code", source) for source in (ENVIRONMENT, DATA, RESUME)),
        _cell("markdown", "## Training"),
        *(_cell("code", source) for source in (RUNS, SEARCH)),
        _cell("markdown", "## Results on validation"),
        *(_cell("code", source) for source in (COMPARE, EXPORT)),
    ]
    llm = [
        *_start(LLM_INTRO, constants, ["llm"]),
        *(_cell("code", source) for source in (LLM_SETUP, ENVIRONMENT, DATA)),
        _cell("markdown", "## Models"),
        _cell("code", LLM_MODELS),
        _cell("markdown", "## Results on validation"),
        *(_cell("code", source) for source in (LLM_MEASURE, LLM_RUN)),
    ]
    customer = json.loads((ROOT / "data" / "customer_manifest.json").read_text(encoding="utf-8"))
    expected = {name: customer[name] for name in ("version", "tweets_version")}
    customer_constants = f"{constants}\nEXPECTED_CUSTOMER_DATA = {json.dumps(expected, indent=4)}"
    customer_modules = ["labeling", "customers", "customer_data"]
    label_tweets = [
        *_start(LABEL_INTRO, customer_constants, ["llm", *customer_modules]),
        *(_cell("code", source) for source in (LLM_SETUP, ENVIRONMENT, DATA, CUSTOMER_DATA)),
        _cell("markdown", "## Labels"),
        *(_cell("code", source) for source in (LLM_MODELS, LABEL_RUN)),
    ]
    train_customers = [
        *_start(CUSTOMER_TRAIN_INTRO, customer_constants, ["decision", "train", *customer_modules]),
        *(_cell("code", source) for source in (INSTALL_EXCEL, ENVIRONMENT, DATA, CUSTOMER_DATA)),
        *(_cell("code", source) for source in (MIXES, RESUME)),
        _cell("markdown", "## Training"),
        _cell("code", CUSTOMER_RUNS),
    ]
    setting = {key: tfidf["params"]["chosen"][key] for key in ("C", "class_weight")}
    final_constants = (
        f"{constants}\nTFIDF_SETTING = {setting}\nFINE_TUNED = {json.dumps(FINE_TUNED, indent=4)}"
    )
    final = [
        *_start(
            FINAL_INTRO,
            final_constants,
            ["decision", "train", "baselines", "llm", "labeling", "customers", "customer_data"],
        ),
        *(_cell("code", source) for source in (LLM_SETUP, ENVIRONMENT, DATA, FINAL_DATA)),
        _cell("markdown", "## Fast models"),
        *(_cell("code", source) for source in (LLM_MODELS, FINAL_SAVE, FINAL_FAST)),
        _cell("markdown", "## LLMs"),
        _cell("code", FINAL_LLM),
    ]
    return {
        "notebooks/final/final.ipynb": _notebook(final),
        "notebooks/train/train.ipynb": _notebook(train),
        "notebooks/llm/llm.ipynb": _notebook(llm),
        "notebooks/label_tweets/label_tweets.ipynb": _notebook(label_tweets),
        "notebooks/train_customers/train_customers.ipynb": _notebook(train_customers),
    }


def _start(intro: str, constants: str, extra_modules: list[str]) -> list[dict]:
    modules = [
        f"%%writefile src/acv/{name}.py\n"
        + (ROOT / "src" / "acv" / f"{name}.py").read_text(encoding="utf-8").rstrip()
        for name in ("__init__", "text", "evaluate", "data", *extra_modules)
    ]
    return [
        _cell("markdown", intro),
        _cell("code", SETTINGS),
        _cell("code", constants),
        _cell("markdown", "## The package code"),
        *(_cell("code", module) for module in modules),
        _cell("markdown", "## Data"),
    ]


def _notebook(cells: list[dict]) -> str:
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number:02d}"
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def _cell(kind: str, source: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    return {**cell, "execution_count": None, "outputs": []} if kind == "code" else cell


if __name__ == "__main__":
    for path, content in build().items():
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / path).write_text(content, encoding="utf-8", newline="\n")
        print(f"Wrote {path}")
