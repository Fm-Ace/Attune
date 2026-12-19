"""Compare bundled classifiers and an optional rebuilt v6 on identical windows."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ml.classifier import HEAD, V5, V7
from ml.confidence import CONFIDENCE_WEIGHTS, V5_CONFIDENCE, V7_CONFIDENCE
from ml.evaluation import metrics
from ml.selection import DEV, TEST, V8_FIT, check_splits, datasets, encode_rows, predict, read, show


def compare(v6=None):
    groups = {"original": datasets(TEST), "fresh": read("fresh"), "switchback": read("switchback")}
    check_splits([datasets(V8_FIT), read("windows_fit"), datasets(DEV), *groups.values()])
    rows = [row for group in groups.values() for row in group]
    models = [(V5, V5_CONFIDENCE)]
    if v6:
        models.append((v6 / "activity-v6.npy", np.load(v6 / "confidence.npy", allow_pickle=False)))
    models.extend([(V7, V7_CONFIDENCE), (HEAD, CONFIDENCE_WEIGHTS)])
    for head, curve in models:
        weights = np.load(head, allow_pickle=False)
        x = encode_rows("bge", rows, False, tuned=True, head=head)
        predictions = predict(rows, x, weights, curve)
        start = 0
        for name, group in [*groups.items(), ("all", rows)]:
            if name == "all":
                start = 0
            actual = [SimpleNamespace(label=r["expected"]) for r in group]
            guesses = predictions[start:start + len(group)]
            show(f"{head.stem} {name}", metrics(actual, guesses))
            start += len(group)
        wrong = sum(
            label != r["expected"] and score is not None and score >= 0.9
            for r, (label, score) in zip(rows, predictions, strict=True)
        )
        print(f"Errors at 90% confidence or higher: {wrong}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6", type=Path, help="Directory produced by ml.finetune --extend --output")
    compare(parser.parse_args().v6)
