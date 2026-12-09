"""Compare a frequency baseline with a feedforward next-word predictor."""

import argparse
from collections import Counter

CONTEXT = 3
DEMO_TRAIN = ("the editor wrote the report", "the reporter read the report",
              "the team reviewed the draft")
DEMO_TEST = ("the team read the report", "the editor read the update")


def vocabulary(sentences, limit=3000):
    counts = Counter(word for sentence in sentences for word in sentence)
    return {word: index for index, (word, _) in enumerate(counts.most_common(limit-1), 1)}


def examples(sentences, vocab):
    pairs, excluded = [], 0
    for sentence in sentences:
        ids = [vocab.get(word, 0) for word in sentence]
        for end in range(CONTEXT, len(ids)):
            if ids[end]:
                pairs.append((ids[end-CONTEXT:end], ids[end]))
            else:
                excluded += 1
    return pairs, excluded


def hit_rate(targets, rankings, k):
    return sum(y in row[:k] for y, row in zip(targets, rankings, strict=True)) / len(targets)


def evaluate(name, targets, rankings):
    print(f"{name}: top-1={hit_rate(targets, rankings, 1):.3f}, "
          f"top-5={hit_rate(targets, rankings, 5):.3f}")


def run(brown_mode):
    if brown_mode:
        from nltk.corpus import brown

        data = [[w.lower() for w in s if w.isalpha()] for s in brown.sents(categories="news")]
        data = [s for s in data if len(s) >= 4]
        split = int(.8 * len(data))
        train, test = data[:split], data[split:]
    else:
        train = [s.split() for s in DEMO_TRAIN]
        test = [s.split() for s in DEMO_TEST]
    vocab = vocabulary(train)
    fitted, _ = examples(train, vocab)
    held, excluded = examples(test, vocab)
    if not fitted or not held:
        raise ValueError("Need at least one in-vocabulary target in each split")
    held = held[:1000]
    x, y = zip(*held)
    print(f"Evaluated targets: {len(y)}; OOV targets in full test split: {excluded}")
    frequent = [token for token, _ in Counter(y for _, y in fitted).most_common(5)]
    evaluate("Frequency baseline", y, [frequent] * len(y))
    if brown_mode:
        import numpy as np
        from tensorflow import keras

        keras.utils.set_random_seed(42)
        size = len(vocab) + 1
        model = keras.Sequential([
            keras.Input(shape=(CONTEXT,), dtype="int32"),
            keras.layers.Embedding(size, 50),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(size, activation="softmax"),
        ])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        x_train, y_train = zip(*fitted[:50000])
        model.fit(np.asarray(x_train), np.asarray(y_train), epochs=5, batch_size=512)
        scores = model.predict(np.asarray(x), verbose=0)
        scores[:, 0] = -1
        evaluate("Feedforward network", y, np.argsort(-scores, axis=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brown", action="store_true", help="train on Brown news text")
    run(parser.parse_args().brown)
