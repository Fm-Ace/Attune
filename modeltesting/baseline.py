"""Evaluate the existing tracker without starting it or opening a database."""

import numpy as np

from ml.benchmark import evaluate
from ml.classifier import load_classifier
from ml.confidence import CONFIDENCE_WEIGHTS
from modeltesting.bench import examples

if __name__ == "__main__":
    predict = load_classifier()
    for dataset in ("windows_test", "blind"):
        rows = examples(dataset)
        x = np.stack([predict.vector(r["task"], r["title"]) for r in rows])
        print(dataset, evaluate(rows, x, predict.weights, CONFIDENCE_WEIGHTS), flush=True)
