"""Evaluate the existing tracker without starting it or opening a database."""

import json
import sys

import numpy as np

from ml.benchmark import evaluate
from ml.classifier import load_classifier
from ml.confidence import CONFIDENCE_WEIGHTS
from modeltesting.bench import examples

if __name__ == "__main__":
    predict = load_classifier()
    for dataset in sys.argv[1:] or ("windows_test", "blind"):
        rows = examples(dataset)
        x = np.stack([predict.vector(r["task"], r["title"]) for r in rows])
        result = evaluate(rows, x, predict.weights, CONFIDENCE_WEIGHTS)
        if dataset == "fresh":
            truth = np.array([r["expected"] == "useful" for r in rows])
            result["correct"] = ((x @ predict.weights >= 0.1) == truth).astype(int).tolist()
        print(json.dumps(dict(dataset=dataset, **result)), flush=True)
