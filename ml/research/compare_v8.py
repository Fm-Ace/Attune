"""Compare bundled classifiers and an optional rebuilt v6 on identical windows"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ml.classifier import HEAD, V5, V7, V8, V9, V10, V11, V12, V13
from ml.confidence import (
    CONFIDENCE_WEIGHTS,
    V5_CONFIDENCE,
    V7_CONFIDENCE,
    V8_CONFIDENCE,
    V9_CONFIDENCE,
    V10_CONFIDENCE,
    V11_CONFIDENCE,
    V12_CONFIDENCE,
    V13_CONFIDENCE,
)
from ml.evaluation import lower_bound, metrics
from ml.research.selection import (
    DEV,
    TEST,
    V13_FIT,
    check_splits,
    datasets,
    encode_rows,
    evaluate,
    predict,
    read,
    show,
)


def compare(v6=None, *, v9=False, v10=False, v11=False, v12=False, v13=False, only_new=False):
    groups = {"original": datasets(TEST), "fresh": read("fresh"), "switchback": read("switchback")}
    v13 = v13 or only_new
    v12 = v12 or v13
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
    if v13:
        groups["blind13"] = read("blind13")
        groups["blind13b"] = read("blind13b")
    from ml.research.final13 import contrasts

    check_splits(
        [datasets(V13_FIT) + list(contrasts()) + datasets(DEV), read("windows_fit"), *groups.values()]
    )
    if only_new:
        groups = {"blind13b": groups["blind13b"]}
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
        models.append((V12, V12_CONFIDENCE))
    if v13:
        models.append((V13, V13_CONFIDENCE))
        models.append((HEAD, CONFIDENCE_WEIGHTS))
    previous = sum(len(groups.get(name, [])) for name in ("original", "fresh", "switchback", "nearby"))
    historical = previous - len(groups.get("nearby", []))
    missed_v8 = set()
    references = {}
    for head, curve in models:
        weights = np.load(head, allow_pickle=False)
        x = encode_rows("bge", rows, False, tuned=True, head=head)
        predictions = predict(rows, x, weights, curve)
        if v10 and not only_new:
            show(f"{head.stem} previous", evaluate(rows[:previous], x[:previous], weights, curve))
        if v9 and not only_new:
            show(
                f"{head.stem} original 876", evaluate(rows[:historical], x[:historical], weights, curve)
            )
            misses = {
                i
                for i, (label, _) in enumerate(predictions[:historical])
                if rows[i]["expected"] == "distracting" and label != "distracting"
            }
            if head == V8:
                missed_v8 = misses
            if head in (V9, V10, V11, V12, V13, HEAD):
                print(
                    f"Recovered {len(missed_v8 - misses)} v8 misses, introduced {len(misses - missed_v8)}"
                )
        start = 0
        reports = list(groups.items())
        if not only_new:
            reports.append(("all", rows))
        for name, group in reports:
            if name == "all":
                start = 0
            actual = [SimpleNamespace(label=r["expected"]) for r in group]
            guesses = predictions[start : start + len(group)]
            show(f"{head.stem} {name}", metrics(actual, guesses))
            if (name, head) in (("blind12", V11), ("blind13", V12), ("blind13b", V13)):
                references[name] = guesses
            if (name, head) in (("blind12", V12), ("blind13", V13), ("blind13b", HEAD)):
                blind_reference = references[name]
                # Windows for the same task are correlated. Resample whole tasks.
                changes = [
                    (r.label, a[0], b[0])
                    for r, a, b in zip(actual, blind_reference, guesses, strict=True)
                    if a[0] != b[0]
                ]
                fixed = sum(y == new for y, old, new in changes)
                lost = sum(y == old for y, old, new in changes)
                print(f"{name}: {len(changes)} labels changed, {fixed} fixed, {lost} newly wrong")
                tasks = [SimpleNamespace(task=r["task"], label=r["expected"]) for r in group]
                low = lower_bound(tasks, guesses, blind_reference)
                high = -lower_bound(tasks, blind_reference, guesses)
                print(
                    f"{name} vs previous version macro F1, 95% bootstrap interval: {low:.2%} to {high:.2%}"
                )
            start += len(group)
        wrong = sum(
            label != r["expected"] and score is not None and score >= 0.9
            for r, (label, score) in zip(rows, predictions, strict=True)
        )
        print(f"Errors at 90% confidence or higher: {wrong}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v6", type=Path, help="Directory produced by ml.research.finetune --extend --output"
    )
    parser.add_argument("--v9", action="store_true", help="Include v9 and the nearby task pairs")
    parser.add_argument("--v10", action="store_true", help="Include v10 and the public-page test")
    parser.add_argument("--v11", action="store_true", help="Include v11 and the new task switches")
    parser.add_argument("--v12", action="store_true", help="Include v12 and the independent 300 windows")
    parser.add_argument("--v13", action="store_true", help="Include v13 and 160 new non-neutral windows")
    parser.add_argument("--only-new", action="store_true", help="Compare all models on blind13b only")
    args = parser.parse_args()
    compare(
        args.v6,
        v9=args.v9,
        v10=args.v10,
        v11=args.v11,
        v12=args.v12,
        v13=args.v13,
        only_new=args.only_new,
    )
