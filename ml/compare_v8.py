"""Compare bundled classifiers and an optional rebuilt v6 on identical windows."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ml.classifier import HEAD, V5, V7, V8, V9, V10, V11
from ml.confidence import (
    CONFIDENCE_WEIGHTS, V5_CONFIDENCE, V7_CONFIDENCE, V8_CONFIDENCE,
    V9_CONFIDENCE, V10_CONFIDENCE, V11_CONFIDENCE,
)
from ml.evaluation import lower_bound, metrics
from ml.selection import DEV, TEST, V12_FIT, check_splits, datasets, encode_rows, evaluate, predict, read, show


def compare(v6=None, *, v9=False, v10=False, v11=False, v12=False):
    groups = {"original": datasets(TEST), "fresh": read("fresh"), "switchback": read("switchback")}
    v11 = v11 or v12
    v10 = v10 or v11
    v9 = v9 or v10
    if v9:
        groups["nearby"] = read("nearby")
    if v10:
        groups["field10"] = read("field10")
        groups["recheck"] = read("recheck")
    if v11:
        groups["check11"] = read("check11")
    if v12:
        groups["blind12"] = read("blind12")
    check_splits([datasets(V12_FIT), read("windows_fit"), datasets(DEV), *groups.values()])
    rows = [row for group in groups.values() for row in group]
    models = [(V5, V5_CONFIDENCE)]
    if v6:
        models.append((v6 / "activity-v6.npy", np.load(v6 / "confidence.npy", allow_pickle=False)))
    models.extend([(V7, V7_CONFIDENCE), (V8, V8_CONFIDENCE)])
    if v9:
        models.append((V9, V9_CONFIDENCE))
    if v10:
        models.append((V10, V10_CONFIDENCE))
    if v11:
        models.append((V11, V11_CONFIDENCE))
    if v12:
        models.append((HEAD, CONFIDENCE_WEIGHTS))
    previous = sum(len(groups.get(name, [])) for name in ("original", "fresh", "switchback", "nearby"))
    historical = previous - len(groups.get("nearby", []))
    missed_v8 = set()
    blind_reference = None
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
            if head in (V9, V10, V11, HEAD):
                print(f"Recovered {len(missed_v8 - misses)} v8 misses, introduced {len(misses - missed_v8)}")
        start = 0
        for name, group in [*groups.items(), ("all", rows)]:
            if name == "all":
                start = 0
            actual = [SimpleNamespace(label=r["expected"]) for r in group]
            guesses = predictions[start:start + len(group)]
            show(f"{head.stem} {name}", metrics(actual, guesses))
            if name == "blind12" and head == V11:
                blind_reference = guesses
            if name == "blind12" and head == HEAD and blind_reference is not None:
                # A task's five windows are correlated. Resample whole tasks together.
                tasks = [SimpleNamespace(task=r["task"], label=r["expected"]) for r in group]
                low = lower_bound(tasks, guesses, blind_reference)
                high = -lower_bound(tasks, blind_reference, guesses)
                print(f"Blind v12 minus v11 macro F1, 95% bootstrap interval: {low:.2%} to {high:.2%}")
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
    parser.add_argument("--v11", action="store_true", help="Include v11 and the new task switches")
    parser.add_argument("--v12", action="store_true", help="Include v12 and the independent 300 windows")
    args = parser.parse_args()
    compare(args.v6, v9=args.v9, v10=args.v10, v11=args.v11, v12=args.v12)
