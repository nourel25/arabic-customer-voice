# Arabic Customer Voice

Reads an Arabic customer message and says whether it is a complaint, a neutral question or praise.
The model is a fine-tuned CAMeLBERT-Mix: about 23 ms (p50) for one message on a laptop CPU.
Around it: an API, a model registry with rollback, CI with a quality gate, and monitoring.

```python
import httpx

message = {"text": "لو سمحتم الطلب ماوصلش لحد دلوقتي"}  # "Excuse me, the order has not arrived yet"
httpx.post("http://localhost:8000/predict", json=message).json()
# {"label": "negative", "confidence": 0.968, "probabilities": {...}, "model_version": "camelbert-mix-v2"}
```

![Dashboard while the messages were changing](docs/images/dashboard.jpg)

This traffic is **simulated**. The alert fired when customers switched to Arabic in Latin letters,
although the model's confidence stayed high.

<!-- Video: put the link here, for example: [Watch the 2-minute demo](https://...) -->

## The story

Version 1 learned from public tweets only, and caught 18% of the complaints in customer messages.
After training on customer messages too, version 2 catches 82%, polite complaints included.
The cost: on general tweets, Macro-F1 went down from 0.789 to 0.768.

## Results

Every model was scored once, on tests that were locked until the end: 292 customer messages
labelled by hand, and 5,150 general tweets (ASAD).

| Model | Customer messages, Macro-F1 (95% interval) | Complaints caught | General tweets, Macro-F1 | Messages/s on T4 GPUs |
|---|---|---|---|---|
| Qwen3.8-27B 4-bit | **0.863** (0.824 to 0.901) | 90% | 0.631 | 5.5 |
| Jais-3-7B | 0.836 (0.790 to 0.874) | 82% | 0.659 | 35 |
| **CAMeLBERT-Mix v2 (served)** | 0.806 (0.757 to 0.851) | 82% | 0.768 | 593 |
| TF-IDF, same data as v2 | 0.725 (0.668 to 0.774) | 71% | 0.663 | 7,458 (CPU) |
| CAMeLBERT-Mix v1, tweets only | 0.540 (0.487 to 0.589) | 18% | **0.789** | 520 |

**Qwen is more accurate on customer messages.** We serve the small model because it needs no GPU,
is simple to run, and is about 100 times faster. With GPUs at hand and few messages, Qwen is the
better choice.

Every row uses the most likely label. With a threshold tuned on customer messages, v1 reaches
0.738, and v2 is still better by 0.068 (0.016 to 0.122). All nine models, the confusion matrix and
an analysis of 50 errors are in [docs/evaluation.md](docs/evaluation.md).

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

- **Registry and rollback.** MLflow keeps every model version. Going back to the previous one took
  37 seconds.
- **CI and quality gate.** Every change to `main` runs lint, tests, the alert rules and a real
  request to a freshly built image. A model below fixed floors is refused.
- **Monitoring.** Two alerts: the API is failing, or the messages no longer look like the training
  data.
- **Review file.** Half difficult and half random messages for a person to label. The labels feed
  the next training, and 30% are kept to test it.

## Limitations

- One person labelled the 292 test messages. Nobody has checked them yet.
- The test and part of the training data come from the same two sources, so the score says nothing
  about other companies.
- Arabic in Latin letters is detected, not understood.
- Traffic is simulated, and only sentiment is built. Dialect and topic are not.

All limits, and one rule that the served model did not meet, are in
[docs/limitations.md](docs/limitations.md).

## Run it

You need Docker and about 2 GB of free memory. The trained weights are not published, because of
the [licences of the data](docs/data.md). Without them, the whole system runs with a tiny random
model. It is only for trying the system, and its answers mean nothing:

```bash
pip install -e ".[serve,train,dev]"        # Python 3.11 or newer
python tests/tiny_model.py models/tiny
docker compose -f docker-compose.yml -f docker-compose.tiny.yml up --build
```

With the weights in `models/serving/`, one command is enough: `docker compose up`.

Then open the [API](http://localhost:8000/docs), the [dashboard](http://localhost:3000), the
[alerts](http://localhost:9090/alerts) or [MLflow](http://localhost:5000).

## More

- [Evaluation](docs/evaluation.md): all scores, the errors, and ONNX against PyTorch
- [Operations](docs/operations.md): alerts, when to train again, training and rollback
- [Limitations](docs/limitations.md) and [design decisions](docs/design.md)
- [Data and licences](docs/data.md): five public sources with different licences. No message text
  and no weights are in this repository.
