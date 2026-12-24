# Arabic Customer Voice: design

Approved on 2026-12-23. This file records the decisions. The results are in
[evaluation.md](evaluation.md), and running the system is in [operations.md](operations.md).

## What this is

A small Arabic classifier that reads a customer message and labels it. It never
replies. Tasks are added one at a time, and the whole system works end to end for
the first before the second starts:

1. Sentiment: negative / neutral / positive
2. Dialect: Egyptian / Gulf / MSA
3. Topic: delivery, returns, price, quality, ...

It is a portfolio project. Everything runs locally with `docker compose up`.

**Out of scope:** hosting, Kubernetes, Airflow, generating replies.

## Decisions

| Area | Decision | Why |
|---|---|---|
| Sentiment data | ASAD TRAINING (55,000 tweets) | Largest labelled set, mostly Saudi; collected and annotated by Lucidya |
| Text source | `asalhi/KAUST_Sen_Ana` on GitHub, pinned commit | Kaggle ships IDs and labels only; the KAUST text platform is offline |
| Main model | MARBERTv2, fine-tuned with PyTorch | Every top team in the ASAD competition used MARBERT |
| Second model | CAMeLBERT-Mix, same code | Apache-2.0; MARBERT is for research use only |
| Training | Kaggle notebook, Colab as fallback | Published weekly GPU quota and background runs |
| LLM comparison | Jais-3-7B and Qwen3.8-27B (4-bit) on Kaggle | Strong opponents, measured on the same GPU as our model |
| Serving | FastAPI + ONNX Runtime on CPU | Cheap to run, no GPU needed |
| Tracking | Local MLflow; a script imports a zip exported by Kaggle | No tunnels or shared credentials |
| Served model | CAMeLBERT-Mix trained on ASAD, customer messages and LLM-labelled tweets (`camelbert-mix-labelled-llm-seed0`) | Best data mix in all four paired runs; not separable from MARBERTv2, and it is smaller and Apache-2.0 |
| Complaint rule | Catch at least 80% of the complaints in customer messages; the served model does so with its most likely label, without a threshold | A missed complaint costs more than an extra message to review. The older models needed a threshold |
| Quality gate | Fixed floors: Macro-F1 0.81 and complaint recall 0.80 on the 97 tuning messages, Macro-F1 0.776 on ASAD validation | Fixed numbers stop many small drops from adding up. Changing one needs a commit with a reason. The tests are never part of the gate |
| Model and image | The model is inside the image, so one tag is one model; rollback means the previous tag | Works offline and cannot change unnoticed |
| Alerts | Two: the API fails; the messages changed | Each one asks for an action |
| Sign of changed messages | Low confidence, or words cut into many tokenizer pieces | The model is sure and wrong about Arabic in Latin letters, so confidence alone stays silent |
| Prediction log | Masked text, kept 30 days on this computer | Needed for the drift report and the review file. Names inside a sentence are not masked |
| Review file | Half difficult messages, half random, without the model's answer. 30% of the labels are kept to test the next model | Difficult ones teach the most; random ones find mistakes made with high confidence and make the quality estimate usable |
| Training again | At least 200 reviewed messages with estimated accuracy below 0.75, or 50 complaints with fewer than 70% caught, or `MessagesChanged` confirmed by the review | First guess, to be set again from the first 200 real messages |
| LLM instead of our model | Not in this version | Qwen is better on customer messages, but needs GPUs. The customer test is used up, so a mix of both could not be tested fairly |
| Dialect and topic | Version 2: labels by hand first, then a separate small model | Sentiment stays untouched and does not need a new check |

## Data rules

- Personal data is masked before anything is written to `data/processed/`: links,
  usernames, emails, and any number of six digits or more (phones, national IDs,
  order numbers).
- Duplicates are removed before splitting, using an aggressive normalized key.
- If the same text appears with different labels, every copy is dropped.
- Any training tweet whose text also appears in the competition's TEST1 is
  dropped, so a TEST1 score stays honest.
- A training tweet that shares about 90% of its words with a validation, test or
  TEST1 tweet is dropped too. This is mostly spam that changes one word.
- The split is decided by a hash of the text, not by a random seed. A message can
  never move between train, validation and test when more data is added.
- Tweet text is never committed or published. The repo holds the download script
  and a manifest with counts and checksums.

## Evaluation rules

- Metrics: Macro-F1 (main), F1 per class, confusion matrix, with a bootstrap
  confidence interval.
- Tuning and day-to-day comparison use validation. Test is opened once, for the
  final comparison of all models.
- Every model in the final comparison is reported twice: with its most likely label,
  and with a threshold that catches 80% of complaints. Thresholds come from ASAD
  validation for the ASAD test, and from the 97 tuning messages for customer messages.
- Two headline comparisons were fixed on 2026-12-24, before the test was opened, each with
  a paired 95% interval: on customer messages, the served model against the older
  CAMeLBERT with its threshold; on the ASAD test, the served model against the older
  MARBERTv2. All other differences are descriptive.
- A separate test of about 300 real customer messages is labelled by hand. There,
  **a polite complaint counts as negative**, because ASAD often labels it neutral.
  Half are Saudi customer care tweets and half are company reviews. They are chosen by
  fixed rules, never by a model, and star ratings are not used as labels.
- Results are reported as they are, including when our model loses.

## Final result (2026-12-24)

The tests were opened once. Both headline comparisons are paired, with a 95% interval:

- **Customer messages (292):** served model 0.806, older CAMeLBERT with its threshold 0.738.
  Difference +0.068 (0.016 to 0.122).
- **ASAD test (5,150):** served model 0.768, older MARBERTv2 0.793. Difference -0.025
  (-0.038 to -0.012). This confirms the cost that was accepted on validation.

Qwen3.8-27B beats the served model on customer messages (0.863). The LLM-labelled tweets helped
only with the most likely label; with thresholds, the model without them is as good (0.801
against 0.791). All scores are in
`reports/final/results.json`, and the causes of 50 errors in `reports/final/errors.csv`.

## Known limits

- ASAD's licence is unclear: Kaggle's rules restrict the data to the competition,
  the paper says it is free for research, and the GitHub copy has no licence.
- The published 0.792 Macro-F1 was measured on TEST2, which cannot be separated
  from the released file, and it came from a five-model ensemble. We do not
  compare against it.
- ASAD is tweets, not customer tickets, and it often labels a calm complaint neutral.
  A trial run showed the effect before any scoring: of 292 customer messages, 159 are
  labelled negative by hand, but MARBERTv2 calls only 23 negative, or 42 with the 80%
  threshold. The threshold does not carry over to customer messages. That count is why the
  models were trained again, so the 292 are not entirely unseen. They were never used to
  choose the new model.
- **The rule for ASAD was not met.** It allowed a drop of 0.01 on ASAD validation. The served
  model scores 0.786 against 0.807 for the older MARBERTv2 (0.794 for the older CAMeLBERT).
  It was accepted as an exception because customer messages are the target. The cost: 411 of
  3,548 neutral tweets are now called negative, against 160 before.
- The extra training messages come from the same two sources as the customer test. Near
  copies were removed, but the score says nothing about companies outside them.
- One person labelled all customer messages, with the same rules that the LLMs received.
- The LLMs answer without thinking and run in `transformers`, not in an optimised
  server such as vLLM. Their best possible accuracy and speed may be higher.

## Steps

1. Data and baselines
2. Fine-tuning and evaluation
3. API and image
4. MLflow and registry
5. CI
6. Monitoring
7. Drift and review file
8. README
