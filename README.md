# Arabic Customer Voice

Reads an Arabic customer message and says whether it is a complaint, a neutral question or
praise. It never replies. The model is a fine-tuned CAMeLBERT-Mix that answers in under 30 ms
on a laptop CPU. Around it: an API, a model registry with rollback, CI with a quality gate,
monitoring, and a way to turn weak answers into new training data.

```python
import httpx

message = {"text": "لو سمحتم الطلب ماوصلش لحد دلوقتي"}
httpx.post("http://localhost:8000/predict", json=message).json()
# {"label": "negative", "confidence": 0.968, "probabilities": {...}, "model_version": "camelbert-mix-v2"}
```

A polite complaint is still a complaint. That sentence ("excuse me, the order has not arrived
yet") is why the model was trained twice: the first version gave it 1% negative.

This is a portfolio project. It runs locally, all its traffic is **simulated**, and dialect
and topic are not built yet.

## Results

Every model was scored once on two tests that were locked until the end:

- **Customer messages:** 292 real messages to Saudi companies and reviews of Arabic apps and
  services, labelled by hand.
- **ASAD test:** 5,150 general Arabic tweets.

| Model | Customer messages, Macro-F1 (95% interval) | Complaints caught | ASAD test, Macro-F1 | Messages/s | Cost per 1,000 |
|---|---|---|---|---|---|
| Qwen3.8-27B 4-bit | **0.863** (0.824 to 0.901) | 90% | 0.631 | 5.5 | $0.0403 |
| Jais-3-7B | 0.836 (0.790 to 0.874) | 82% | 0.659 | 35 | $0.0063 |
| **CAMeLBERT-Mix v2 (served)** | 0.806 (0.757 to 0.851) | 82% | 0.768 | 593 | $0.0002 |
| MARBERTv2 v2 | 0.804 (0.758 to 0.842) | 81% | 0.780 | 648 | $0.0002 |
| TF-IDF + logistic regression, same data as v2 | 0.725 (0.668 to 0.774) | 71% | 0.663 | 7,458 on CPU | |
| CAMeLBERT, ready-made | 0.686 (0.633 to 0.732) | 46% | 0.527 | 545 | $0.0002 |
| CAMeLBERT-Mix v1, tweets only | 0.540 (0.487 to 0.589) | 18% | 0.789 | 520 | $0.0002 |
| MARBERTv2 v1, tweets only | 0.521 (0.470 to 0.569) | 14% | **0.793** | 641 | $0.0002 |

Speed is on Kaggle's T4 GPUs: two for the LLMs, one for the others, with PyTorch. Cost assumes
$0.40 per GPU hour and a GPU that is always busy. Every row uses the most likely label. On
customer messages, both LLMs got the labelling rules and five examples. All scores, with F1 per class and confusion
matrices, are in [reports/final/results.json](reports/final/results.json).

What this says:

- **Our model does not win on customer messages. Qwen does**, by 0.01 to 0.10 (95% interval).
  We still serve the small model: it needs no GPU, it is simple to run, and it is about 100
  times faster. With GPUs at hand and few messages, Qwen is the better choice. Jais scores
  higher than our model too, but that gap could be chance.
- **Training on customer messages worked.** The served model beats the older CAMeLBERT, even
  with a threshold chosen on customer messages, by 0.068 (0.016 to 0.122). A simpler option
  comes closer: the ready-made CAMeLBERT with such a threshold scores 0.754.
- **It cost something.** On general tweets the served model is 0.025 worse than the older
  MARBERTv2 (0.012 to 0.038). ASAD often labels a calm complaint neutral, and we do not.
- **The goal of catching 80% of complaints is met, but not proven.** 130 of 159 is 82%, and with
  this few messages the true share could be anywhere from 75% to 87%.

The two differences between our own models were chosen before the tests were opened. The rest
of the table is descriptive.

### Confusion matrix on customer messages

| Label by hand | Model: negative | Model: neutral | Model: positive | F1 |
|---|---|---|---|---|
| Negative (159) | 130 | 25 | 4 | 0.836 |
| Neutral (76) | 18 | 55 | 3 | 0.696 |
| Positive (57) | 4 | 2 | 51 | 0.887 |

### What it still gets wrong

An AI assistant (Claude), not a person, read 50 random errors, 30 from the customer messages
and 20 from ASAD:

| Cause | Customer messages | ASAD |
|---|---|---|
| On the line between a question and a calm complaint | 11 | 0 |
| The meaning is implied, or needs context | 4 | 5 |
| The label itself is debatable | 7 | 1 |
| ASAD's rule for neutral differs from ours | 0 | 7 |
| Praise and complaint in one message | 6 | 0 |
| One word misled the model | 2 | 3 |
| Irony or humour | 0 | 4 |

No label was changed after this. 12 of the 50 were wrong with a confidence of 0.9 or more, so
high confidence is no guarantee.

## How it works

```mermaid
flowchart LR
  subgraph kaggle [Kaggle GPU]
    train[Fine-tune and compare]
  end
  subgraph local [Your computer, docker compose]
    registry[MLflow registry] -->|quality gate, then deploy| api[FastAPI + ONNX Runtime]
    api -->|metrics| prometheus[Prometheus + 2 alerts] --> grafana[Grafana]
    api -->|masked messages| log[Prediction log]
  end
  data[Tweets and customer messages] --> train --> registry
  log --> drift[Drift report]
  log --> review[Review file] -->|labels by a person| data
```

- **Data.** 55,000 ASAD tweets, plus labelled customer messages and 3,599 customer care tweets
  that Jais and Qwen labelled the same way. Duplicates and near copies of test messages are
  removed first.
- **Serving.** The model is inside the image, so one tag is one model. The container runs as a
  normal user with a read-only file system.
- **Registry.** `promote` refuses a model below fixed floors. Going back to the previous model
  took 37 seconds.
- **CI.** Lint, tests, alert rules, the quality gate, and a real request to a freshly built image.

ONNX was compared with PyTorch on the same laptop, with 4 threads:

| | Size | One message, p50 / p95 | Batch | Macro-F1, 97 tuning messages |
|---|---|---|---|---|
| PyTorch | 436 MB | 28 / 37 ms | 45/s | 0.842 |
| **ONNX 32-bit (served)** | 438 MB | 23 / 29 ms | 42/s | 0.842, no answer changed |
| ONNX 8-bit | 111 MB | 10 / 12 ms | 89/s | 0.812 |

The 97 messages helped to choose the model, so they are not its result. The table above is.

## Run it

You need Docker and about 2 GB of free memory.

**Without the trained weights** (they are not published, see [Licences](#data-and-licences)),
the whole system runs with a tiny random model. Its answers mean nothing:

```bash
pip install -e ".[serve,train,dev]"        # Python 3.11 or newer
python tests/tiny_model.py models/tiny
docker compose -f docker-compose.yml -f docker-compose.tiny.yml up --build
```

**With the weights** in `models/serving/`:

```bash
docker compose up
```

| | |
|---|---|
| API and its documentation | http://localhost:8000/docs |
| Dashboard | http://localhost:3000 |
| Alerts | http://localhost:9090/alerts |
| MLflow | http://localhost:5000 |

Use Python or the page at `/docs` to try Arabic text. `curl` in a Windows terminal turns Arabic
letters into question marks before it sends them.

The API offers `/predict`, `/predict/batch` (up to 64 messages), `/health`, `/ready` and
`/metrics`. Settings are environment variables: `ACV_MODEL_DIR`, `ACV_MAX_BATCH`,
`ACV_THREADS`, and `ACV_LOG_DIR` for the prediction log.

## Monitoring

```bash
python scripts/simulate_traffic.py      # 5 minutes of normal messages, then 8 of changed ones
```

![Dashboard during a simulated change](docs/images/dashboard.jpg)

**All of this traffic is simulated.** In the second phase, customers write Arabic in Latin
letters. The model calls all ten of those sentences neutral, with a mean confidence of 0.81,
although six of them hold a complaint.
An alert on confidence alone would stay silent, so there is a second signal: how many pieces
the tokenizer cuts a word into. It is about 1.3 normally and 3.1 here.

| Alert | Fires when | What to do |
|---|---|---|
| `ApiFailing` | The API is down, or over 5% of the answers are server errors | Read the logs, or roll back |
| `MessagesChanged` | Over 25% of messages have a confidence below 0.6 (12% is normal), or over 10% are cut into more than 2 pieces per word (1% is normal) | Run the drift report, label the review file |

## When to train again

```bash
docker compose cp api:/predictions data/
python -m acv.drift --split 2026-12-24T12:00:00     # before this moment is the normal period
python -m acv.review make                           # an Excel file with 100 messages
python -m acv.review save data/review/2026-12-24.xlsx
```

Half of the review file is difficult messages and half is random ones, because the model can also
be sure and wrong. The file does not show the model's answer. `save` keeps 30% of the labels to
test the next model and gives the rest to its training, without anything close to a test message.
It also estimates how good the current model is on all logged messages.

Train again when one of these is true:

- On at least 200 reviewed messages, the estimated accuracy is below 0.75 (it is 0.81 on the
  customer test).
- On at least 50 reviewed complaints, fewer than 70% are caught (82% on the customer test).
- `MessagesChanged` fires, and the review shows that the model is wrong on the new messages.

With 200 messages the accuracy is known to about 6 points. These limits are a first guess, until
there is real traffic. 200 labels are also too few to teach the model a new kind of message, so a
trigger starts an investigation, not a training run.

## Limits

- One person labelled all 292 test messages, and some labels are debatable. A second person has
  not checked them.
- The customer test and part of the training data come from the same two sources. The score says
  nothing about companies outside them.
- An early trial showed that v1 called only 23 of the 292 messages negative, and that led to v2.
  The 292 were not used to choose v2, but they are not entirely unseen.
- Both LLMs labelled part of our training data, and they were given the same labelling rules as
  the person who labelled the test.
- The LLMs ran in `transformers`, without an optimised server, so they can be faster than this.
- Arabic in Latin letters is detected, not understood.
- Phone numbers, user names, links and e-mails are masked. Names of people are not.
- The alert limits come from validation data, not from real traffic.

## Reproduce the training

```bash
python -m acv.data                   # download ASAD, clean, remove duplicates, split
python -m acv.baselines tfidf        # the simplest baseline
python -m acv.customer_data          # customer messages for training
python scripts/build_notebook.py     # writes the Kaggle notebooks from src/acv
pytest
```

The notebooks in `notebooks/` run on Kaggle's free T4 GPUs and save checkpoints, so a stopped run
continues. Then `python -m acv.export` turns a trained model into ONNX, `python -m acv.registry`
registers it, and `python scripts/deploy.py` runs it. `python -m acv.final` computes the results
above from the probabilities that the final notebook saves.

Decisions and their reasons are in [docs/design.md](docs/design.md). Each step is explained in
Egyptian Arabic in [docs/explain/](docs/explain/).

## Data and licences

No message text and no weights are in this repository. The scripts download the sources from
pinned versions and check their checksums.

| Source | Used for | Licence |
|---|---|---|
| [ASAD](https://github.com/asalhi/KAUST_Sen_Ana) tweets | Training, test | Unclear: Kaggle limits it to the competition, the paper allows research |
| [Saudi Bank Sentiment Dataset](https://github.com/iwan-rg/Saudi-Bank-Sentiment-Dataset) | Training | GPL-3.0 |
| [AraCust](https://www.kaggle.com/datasets/alhanouf6051/aracust) | Training | CC BY 4.0 (paper) |
| [Saudi Customer Care Tweets](https://www.kaggle.com/datasets/alshreefabdullh/saudi-customer-care-tweets) | Training, customer test | MIT |
| [Arabic Company Reviews](https://www.kaggle.com/datasets/fahdseddik/arabic-company-reviews) | Training, customer test | CC BY-SA 4.0 |

CAMeLBERT-Mix itself is Apache-2.0, but that covers only the weights we started from. This is why
the trained weights and the image are not published.
