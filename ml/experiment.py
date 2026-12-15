"""Offline experiments only. Run with python -m ml.experiment."""
import csv
from pathlib import Path
from collections import Counter

import numpy as np

from ml.classifier import HEAD, MODEL, REVISION, SIMILARITY, classify, features, label, load_encoder, model_folder


def read(name):
    """Read a labeled CSV from the same directory as this script."""
    with Path(__file__).with_name(name + ".csv").open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def embeddings(rows):
    """Encode each distinct title and task once across all evaluation rounds."""
    encode = load_encoder(Path(model_folder(MODEL, REVISION)), use_cls=True)
    vectors = {}
    for row in rows:
        for key in ("task", "title"):
            text = row[key]
            if text not in vectors:
                v = encode(text).numpy()
                vectors[text] = v / np.linalg.norm(v)
    return vectors


def fit(rows, vectors):
    """Fit ridge regression with NumPy. Neutral windows are handled by rules."""
    x = np.stack([features(vectors[r["task"]], vectors[r["title"]]) for r in rows])
    y = np.array([1 if r["expected"] == "useful" else -1 for r in rows])
    return x.T @ np.linalg.solve(x @ x.T + 3 * np.eye(len(x)), y)


def evaluate(rows, vectors, weights):
    """Count expected and predicted label pairs for the baseline or trained model."""
    counts = Counter()
    for r in rows:
        x = features(vectors[r["task"]], vectors[r["title"]])
        if weights is None:
            guess = label(r["app"], r["title"], x[SIMILARITY])
        else:
            guess = classify(r["app"], r["title"], x, weights)
        counts[r["expected"], guess] += 1
    return counts


if __name__ == "__main__":
    groups = ["workflows", "holdout", "unseen", "verification"]
    train = [r for name in groups + ["calibration", "check", "contrast"] for r in read(name)
             if r["expected"] != "neutral"]
    test = read("audit")
    for key in ("task", "title"):
        assert not {r[key] for r in test} & {r[key] for r in train}
    vectors = embeddings(train + test + [r for name in groups for r in read(name)])
    total = Counter()
    # Exclude repeated tasks and titles so training can't reuse a test example.
    for name in groups:
        rows = read(name)
        tasks = {r["task"] for r in rows}
        titles = {r["title"] for r in rows}
        subset = [r for r in train if r["task"] not in tasks and r["title"] not in titles]
        counts = evaluate(rows, vectors, fit(subset, vectors))
        print(name, counts)
        total.update(counts)
    print("Combined", total)
    weights = fit(train, vectors)
    print("Original", evaluate(test, vectors, None))
    print("Candidate", evaluate(test, vectors, weights))
    np.testing.assert_allclose(weights, np.load(HEAD), atol=1e-4)
