"""Compare bundled classifiers and an optional rebuilt v6 on identical windows."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ml.classifier import HEAD, V5, V7, V8, V9
from ml.confidence import CONFIDENCE_WEIGHTS, V5_CONFIDENCE, V7_CONFIDENCE, V8_CONFIDENCE, V9_CONFIDENCE
from ml.evaluation import metrics
from ml.selection import DEV, TEST, V10_FIT, check_splits, datasets, encode_rows, evaluate, predict, read, show


def compare(v6=None, *, v9=False, v10=False):
    groups = {"original": datasets(TEST), "fresh": read("fresh"), "switchback": read("switchback")}
    v9 = v9 or v10
    if v9:
        groups["nearby"] = read("nearby")
    if v10:
        groups["field10"] = read("field10")
        groups["recheck"] = read("recheck")
    check_splits([datasets(V10_FIT), read("windows_fit"), datasets(DEV), *groups.values()])
    rows = [row for group in groups.values() for row in group]
    models = [(V5, V5_CONFIDENCE)]
    if v6:
        models.append((v6 / "activity-v6.npy", np.load(v6 / "confidence.npy", allow_pickle=False)))
    models.extend([(V7, V7_CONFIDENCE), (V8, V8_CONFIDENCE)])
    if v9:
        models.append((V9, V9_CONFIDENCE))
    if v10:
        models.append((HEAD, CONFIDENCE_WEIGHTS))
    previous = len(rows) - len(groups.get("field10", [])) - len(groups.get("recheck", []))
    historical = previous - len(groups.get("nearby", []))
    missed_v8 = set()
    for head, curve in models:
        weights = np.load(head, allow_pickle=False)
        x = encode_rows("bge", rows, False, tuned=True, head=head)
        predictions = predict(rows, x, weights, curve)
        if v10:
            show(f"{head.stem} previous", evaluate(rows[:previous], x[:previous], weights, curve))
        if v9:
            show(f"{head.stem} original 876", evaluate(rows[:historical], x[:historical], weights, curve))
            misses = {i for i, (label, _) in enumerate(predictions[:historical])
                      if rows[i]["expected"] == "distracting" and label != "distracting"}
            if head == V8:
                missed_v8 = misses
            if head in (V9, HEAD):
                print(f"Recovered {len(missed_v8 - misses)} v8 misses, introduced {len(misses - missed_v8)}")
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
    parser.add_argument("--v9", action="store_true", help="Include v9 and the nearby task pairs")
    parser.add_argument("--v10", action="store_true", help="Include v10 and the public-page test")
    args = parser.parse_args()
    compare(args.v6, v9=args.v9, v10=args.v10)
