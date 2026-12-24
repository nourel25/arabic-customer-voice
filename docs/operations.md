# Operations

How to watch the system, decide when to train again, train, and go back to an older model.

## The API

It offers `/predict`, `/predict/batch` (up to 64 messages), `/health`, `/ready` and `/metrics`.
Settings are environment variables: `ACV_MODEL_DIR`, `ACV_MAX_BATCH`, `ACV_THREADS`, and
`ACV_LOG_DIR` for the prediction log.

The model is inside the image, so one tag is one model. The container runs as a normal user with
a read-only file system.

Use Python or the page at `/docs` to try Arabic text. `curl` in a Windows terminal turns Arabic
letters into question marks before it sends them.

## Alerts

```bash
python scripts/simulate_traffic.py      # 5 minutes of normal messages, then 8 of changed ones
```

**All of this traffic is simulated.** In the second phase, customers write Arabic in Latin
letters. The model calls all ten of those sentences neutral, with a mean confidence of 0.81,
although six of them hold a complaint.
An alert on confidence alone would stay silent, so there is a second signal: how many pieces
the tokenizer cuts a word into. It is about 1.3 normally and 3.1 here.

| Alert | Fires when | What to do |
|---|---|---|
| `ApiFailing` | The API is down, or over 5% of the answers are server errors | Read the logs, or roll back |
| `MessagesChanged` | Over 25% of messages have a confidence below 0.6 (12% is normal), or over 10% are cut into more than 2 pieces per word (1% is normal) | Run the drift report, label the review file |

The rules are in [monitoring/alerts.yml](../monitoring/alerts.yml), and CI runs them on made-up
numbers. Alerts show on the dashboard and at http://localhost:9090/alerts. Nothing sends them to
a person.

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

## Train

```bash
python -m acv.data                   # download ASAD, clean, remove duplicates, split
python -m acv.baselines tfidf        # the simplest baseline
python -m acv.customer_data          # customer messages for training
python scripts/build_notebook.py     # writes the Kaggle notebooks from src/acv
pytest
```

The notebooks in `notebooks/` run on Kaggle's free T4 GPUs and save checkpoints, so a stopped run
continues. `python -m acv.final` computes the [results](evaluation.md) from the probabilities that
the final notebook saves.

## Deploy and roll back

```bash
docker compose up -d mlflow
python -m acv.registry import                                 # the training reports
python -m acv.export <trained> models/candidate/<name> --version <name>    # to ONNX
python -m acv.registry register <run> models/candidate/<name>
python -m acv.registry promote <number>                       # the quality gate, then production
python scripts/deploy.py                                      # build the image and run it
```

`promote` refuses a model below fixed floors. To roll back, promote the older number and deploy
again. Going back to the previous model took 37 seconds.
