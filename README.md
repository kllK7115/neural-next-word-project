# Neural Next-Word Prediction Project

**Project by Khalid**

A feedforward autocomplete model predicts one word from the preceding three. The workflow builds a vocabulary from training sentences, creates self-supervised examples, and evaluates exact next-word matches.

| Metric | Reported neural model |
| --- | ---: |
| Top-1 accuracy | 14.5% |
| Top-5 accuracy | 31.1% |

The source run scored the first 1,000 held-out examples with in-vocabulary targets. The percentages measure agreement with the recorded continuation. Other sensible continuations can still count as misses. The model has only three words of context, and the excluded out-of-vocabulary targets limit what these scores describe.

## Run

```bash
python benchmark.py
```

The default run demonstrates train-only vocabulary, OOV counting, and a frequency baseline on a small built-in corpus. For the neural comparison on Brown news:

```bash
python -m pip install nltk tensorflow numpy
python -m nltk.downloader brown
python benchmark.py --brown
```

The runnable version adds a frequency baseline, reports unknown targets, and excludes the unknown ID from neural suggestions. The offline checks were run. The table comes from the supplied project output, and full neural training was not repeated.

[NLTK Brown Corpus documentation](https://www.nltk.org/book/ch02.html)
