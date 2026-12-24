# Limitations

## The score

- One person labelled all 292 test messages, and some labels are debatable. A second person has
  not checked them.
- The customer test and part of the training data come from the same two sources. Near copies were
  removed, but the score says nothing about companies outside them.
- An early trial showed that v1 called only 23 of the 292 messages negative, and that led to v2.
  The 292 were not used to choose v2, but they are not entirely unseen.
- Both LLMs labelled part of our training data, and they were given the same labelling rules as
  the person who labelled the test.
- The LLMs answer without thinking and ran in `transformers`, without an optimised server such as
  vLLM. They can be faster than this, and perhaps more accurate.
- ASAD is tweets, not customer tickets, and it often labels a calm complaint neutral.
- The published 0.792 Macro-F1 on ASAD was measured on a part that cannot be separated from the
  released file, with an ensemble of five models. We do not compare against it.

## The rule for ASAD that was not met

A rule was written before training: the new model may lose at most 0.01 Macro-F1 on ASAD
validation. **The served model broke it.** It scores 0.786 against 0.807 for the older MARBERTv2
(0.794 for the older CAMeLBERT).

It was accepted as an exception because customer messages are the target. The cost: 411 of 3,548
neutral tweets are now called negative, against 160 before. The final test showed the same loss:
0.768 against 0.793.

## The system

- Arabic in Latin letters is detected, not understood.
- The alerts notice unusual writing and doubt. A new topic in ordinary Arabic could pass unnoticed.
  This is why half of the review file is random.
- All traffic is simulated. The alert limits come from validation data, not from real traffic.
- Phone numbers, user names, links and e-mails are masked. Names of people are not.
- Only sentiment is built. Dialect and topic are not.

## The licence of the data

ASAD's licence is unclear, so the trained weights are not published. See [data.md](data.md).
