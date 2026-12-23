"""Read labeled examples and train a basic scoring model"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from ml.classifier import (
    MODEL,
    ORIGINAL,
    REVISION,
    SIMILARITY,
    classify,
    features,
    label,
    load_encoder,
    model_folder,
)
from ml.fitting import ridge

GROUPS = ("workflows", "holdout", "unseen", "verification")
TRAINING_SETS = (*GROUPS, "calibration", "check", "contrast")


def read(name):
    """Read a labeled CSV from the shared datasets folder."""
    with (Path(__file__).resolve().parents[1] / "datasets" / f"{name}.csv").open(
        encoding="utf-8-sig"
    ) as file:
        # DictReader uses the header row as dictionary keys
        return list(csv.DictReader(file))


def embeddings(rows, *, tuned=False):
    """Encode each distinct title and task once across all evaluation rounds."""
    encode = load_encoder(Path(model_folder(MODEL, REVISION)), use_cls=True, tuned=tuned)
    vectors = {}
    for row in rows:
        for key in ("task", "title"):
            text = row[key]
            if text not in vectors:
                v = encode(text).numpy()
                vectors[text] = v / np.linalg.norm(v)
    return vectors


def fit(rows, vectors, penalty=3.0):
    """Fit ridge regression with NumPy. Neutral windows are handled by rules."""
    x = np.stack([features(vectors[r["task"]], vectors[r["title"]]) for r in rows])
    y = np.array([1 if r["expected"] == "useful" else -1 for r in rows])
    return ridge(x, y, penalty)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--context", action="store_true", help="Add 48 examples of similar-looking work and distractions"
    )
    parser.add_argument("--penalty", type=float, default=3.0, help="Ridge regularization strength")
    parser.add_argument(
        "--output",
        type=Path,
        help="Write a new experimental .npy head without overwriting existing weights",
    )
    args = parser.parse_args()
    if not np.isfinite(args.penalty) or args.penalty <= 0:
        parser.error("Choose a positive finite penalty.")
    if args.output and (args.output.suffix != ".npy" or args.output.exists()):
        parser.error("Use a new .npy path. Existing files are never replaced.")
    datasets = {name: read(name) for name in TRAINING_SETS}
    if args.context:
        datasets["context"] = read("context")
    train = [r for rows in datasets.values() for r in rows if r["expected"] != "neutral"]
    test = read("audit")
    for key in ("task", "title"):
        assert not {r[key] for r in test} & {r[key] for r in train}
    vectors = embeddings(test + [r for rows in datasets.values() for r in rows])
    total = Counter()
    # Exclude repeated tasks and titles so training can't reuse a test example.
    for name in GROUPS:
        rows = datasets[name]
        tasks = {r["task"] for r in rows}
        titles = {r["title"] for r in rows}
        subset = [r for r in train if r["task"] not in tasks and r["title"] not in titles]
        counts = evaluate(rows, vectors, fit(subset, vectors, args.penalty))
        print(name, counts)
        total.update(counts)
    print("Combined", total)
    weights = fit(train, vectors, args.penalty)
    print("Original", evaluate(test, vectors, None))
    print("Candidate", evaluate(test, vectors, weights))
    if args.penalty == 3 and not args.context:
        np.testing.assert_allclose(weights, np.load(ORIGINAL, allow_pickle=False), atol=1e-4)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.save(stream, weights, allow_pickle=False)


if __name__ == "__main__":
    main()
