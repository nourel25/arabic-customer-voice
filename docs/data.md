# Data and licences

No message text and no weights are in this repository. The scripts download the sources from
pinned versions and check their checksums.

| Source | Used for | Licence |
|---|---|---|
| [ASAD](https://github.com/asalhi/KAUST_Sen_Ana) tweets | Training, test | Unclear: Kaggle limits it to the competition, the paper allows research, and the GitHub copy has no licence |
| [Saudi Bank Sentiment Dataset](https://github.com/iwan-rg/Saudi-Bank-Sentiment-Dataset) | Training | GPL-3.0 |
| [AraCust](https://www.kaggle.com/datasets/alhanouf6051/aracust) | Training | CC BY 4.0 (paper), CC0 (Kaggle page) |
| [Saudi Customer Care Tweets](https://www.kaggle.com/datasets/alshreefabdullh/saudi-customer-care-tweets) | Training, customer test | MIT |
| [Arabic Company Reviews](https://www.kaggle.com/datasets/fahdseddik/arabic-company-reviews) | Training, customer test | CC BY-SA 4.0 |

CAMeLBERT-Mix itself is Apache-2.0, but that covers only the weights we started from. This is why
the trained weights and the image are not published.

## What the model was trained on

| Source | Negative | Neutral | Positive | Labelled by |
|---|---|---|---|---|
| ASAD, training part | 6,913 | 27,615 | 6,465 | People |
| Saudi Bank Sentiment Dataset | 3,000 | 0 | 0 | People |
| AraCust | 3,000 | 0 | 919 | People |
| Arabic Company Reviews | 3,000 | 0 | 3,000 | The customer's own rating |
| Saudi Customer Care Tweets | 1,995 | 1,548 | 56 | Jais and Qwen, where both agree |

The full ASAD file has 55,000 tweets. After cleaning, 51,352 are left for training, validation and
test. From the banks we kept only the negative tweets, because many complaints there are labelled
neutral or positive.

Of 4,000 customer care tweets, Jais and Qwen gave 3,599 the same label, and only those are used.
On the 97 tuning messages, their shared answers matched the label by hand in 80 of 87.

Duplicates and near copies of test messages are removed first. Personal data is masked. All rules
are in [design.md](design.md#data-rules), and the counts in
[data/manifest.json](../data/manifest.json) and
[data/customer_manifest.json](../data/customer_manifest.json).

## What is in the repository

The labels by hand for the 292 test messages and the 97 tuning messages, by message id and without
the text: [customer_labels.csv](../data/customer_labels.csv) and
[customer_tuning_labels.csv](../data/customer_tuning_labels.csv).
