# Evaluation

Every model was scored once on two tests that were locked until the end:

- **Customer messages:** 292 real messages to Saudi companies and reviews of Arabic apps and
  services, labelled by hand.
- **ASAD test:** 5,150 general Arabic tweets.

The model, the training data and the thresholds were chosen on other data: ASAD validation and 97
customer messages kept for tuning. The rules are in [design.md](design.md#evaluation-rules).

## All models

| Model | Customer messages, Macro-F1 (95% interval) | Complaints caught | ASAD test, Macro-F1 | Messages/s | Cost per 1,000 |
|---|---|---|---|---|---|
| Qwen3.8-27B 4-bit | **0.863** (0.824 to 0.901) | 90% | 0.631 | 5.5 | $0.0403 |
| Jais-3-7B | 0.836 (0.790 to 0.874) | 82% | 0.659 | 35 | $0.0063 |
| **CAMeLBERT-Mix v2 (served)** | 0.806 (0.757 to 0.851) | 82% | 0.768 | 593 | $0.0002 |
| MARBERTv2 v2 | 0.804 (0.758 to 0.842) | 81% | 0.780 | 648 | $0.0002 |
| CAMeLBERT-Mix v2 without the LLM-labelled tweets | 0.757 (0.710 to 0.801) | 60% | 0.768 | 570 | $0.0002 |
| TF-IDF + logistic regression, same data as v2 | 0.725 (0.668 to 0.774) | 71% | 0.663 | 7,458 on CPU | |
| CAMeLBERT, ready-made | 0.686 (0.633 to 0.732) | 46% | 0.527 | 545 | $0.0002 |
| CAMeLBERT-Mix v1, tweets only | 0.540 (0.487 to 0.589) | 18% | 0.789 | 520 | $0.0002 |
| MARBERTv2 v1, tweets only | 0.521 (0.470 to 0.569) | 14% | **0.793** | 641 | $0.0002 |

Speed is on Kaggle's T4 GPUs: two for the LLMs, one for the others, with PyTorch. Cost assumes
$0.40 per GPU hour and a GPU that is always busy. Every row uses the most likely label. On
customer messages, both LLMs got the labelling rules and five examples.

All scores, with F1 per class, confusion matrices, and every model a second time with a threshold
that aims for 80% of complaints, are in
[reports/final/results.json](../reports/final/results.json).

## What this says

- **Our model does not win on customer messages. Qwen does**, by 0.01 to 0.10 (95% interval).
  We still serve the small model: it needs no GPU, it is simple to run, and it is about 100
  times faster. With GPUs at hand and few messages, Qwen is the better choice. Jais scores
  higher than our model too, but that gap could be chance.
- **Training on customer messages worked.** The served model beats the older CAMeLBERT, even
  with a threshold chosen on customer messages (0.738), by 0.068 (0.016 to 0.122). A simpler
  option comes closer: the ready-made CAMeLBERT with such a threshold scores 0.754.
- **It cost something.** On general tweets the served model is 0.025 worse than the older
  MARBERTv2 (0.012 to 0.038). ASAD often labels a calm complaint neutral, and we do not.
- **The goal of catching 80% of complaints is met, but not proven.** 130 of 159 is 82%, and with
  this few messages the true share could be anywhere from 75% to 87%.
- **The LLM-labelled tweets helped only with the most likely label.** With a threshold for each
  model, the one trained without them is as good (0.801 against 0.791).

A polite complaint is still a complaint. "لو سمحتم الطلب ماوصلش لحد دلوقتي" ("excuse me, the order
has not arrived yet") is why the model was trained twice: v1 gave it 1% negative, and v2 gives
it 97%.

The two differences between our own models were chosen before the tests were opened. The rest
of the table is descriptive.

## Confusion matrix on customer messages

| Label by hand | Model: negative | Model: neutral | Model: positive | F1 |
|---|---|---|---|---|
| Negative (159) | 130 | 25 | 4 | 0.836 |
| Neutral (76) | 18 | 55 | 3 | 0.696 |
| Positive (57) | 4 | 2 | 51 | 0.887 |

## What it still gets wrong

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
high confidence is no guarantee. The list, without message text, is in
[reports/final/errors.csv](../reports/final/errors.csv).

## ONNX against PyTorch

Measured on the same laptop, with 4 threads:

| | Size | One message, p50 / p95 | Batch | Macro-F1, 97 tuning messages |
|---|---|---|---|---|
| PyTorch | 436 MB | 28 / 37 ms | 45/s | 0.842 |
| **ONNX 32-bit (served)** | 438 MB | 23 / 29 ms | 42/s | 0.842, no answer changed |
| ONNX 8-bit | 111 MB | 10 / 12 ms | 89/s | 0.812 |

The 97 messages helped to choose the model, so they are not its result. The first table is. The
times are for the model alone. On the [dashboard](images/dashboard.jpg), which times whole
requests, p95 went above 30 ms at the start and while the messages were changing.
