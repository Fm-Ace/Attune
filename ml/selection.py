"""Fit candidate decision layers on public examples. Never open a user's database."""

import argparse
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from ml.classifier import HEAD, USEFUL_CUTOFF, V3, decision, features, load_encoder, model_folder
from ml.compare import MODELS
from ml.confidence import CONFIDENCE_WEIGHTS, V3_CONFIDENCE, fit_confidence, model_confidence
from ml.evaluation import lower_bound, metrics, normalize
from ml.experiment import TRAINING_SETS, read
from ml.fitting import ridge

FIT = (*TRAINING_SETS, "selection", "switches", "context")
DEV = ("windows_test", "field_check", "audit")
TEST = ("release", "sessions", "desktop")


def datasets(names):
    return [row for name in names for row in read(name)]


def check_splits(groups):
    """Generic navigation can repeat. No other title or task can cross a split."""
    for field in ("task", "title"):
        seen = set()
        for rows in groups:
            values = {
                normalize(r[field]) for r in rows if field == "task" or r["expected"] != "neutral"
            }
            if values & seen:
                raise ValueError(f"Overlapping {field}: {values & seen}")
            seen.update(values)


def encode_rows(name, rows, download, *, tuned=False):
    model, revision = MODELS[name]
    folder = Path(model_folder(model, revision, download))
    encode = load_encoder(folder, use_cls=name == "bge", tuned=tuned)
    vectors = {}
    timings = []
    for row in rows:
        for text in (row["task"], row["title"]):
            if text not in vectors:
                start = time.perf_counter()
                v = encode(text).numpy()
                vectors[text] = v / np.linalg.norm(v)
                timings.append((time.perf_counter() - start) * 1000)
    peak = psutil.Process().memory_info()
    print(
        f"{name} | {len(vectors)} distinct strings | median {np.median(timings):.2f} ms | "
        f"p95 {np.percentile(timings, 95):.2f} ms | "
        f"peak {getattr(peak, 'peak_wset', peak.rss) / 2**20:.0f} MiB | "
        f"base encoder {(folder / 'model.safetensors').stat().st_size / 1e6:.1f} MB"
    )
    return np.stack([features(vectors[r["task"]], vectors[r["title"]]) for r in rows])


def calibration(rows, x, weights):
    samples = []
    for row, vector in zip(rows, x, strict=True):
        label, margin = decision(row["app"], row["title"], vector, weights)
        if margin is not None:
            samples.append((margin, label == row["expected"]))
    return fit_confidence(*np.array(samples).T)


def predict(rows, x, weights, curve):
    predictions = []
    for row, vector in zip(rows, x, strict=True):
        label, margin = decision(row["app"], row["title"], vector, weights)
        predictions.append((label, model_confidence(margin, curve)))
    return predictions


def evaluate(rows, x, weights, curve):
    return metrics([SimpleNamespace(label=r["expected"]) for r in rows], predict(rows, x, weights, curve))


def show(name, result):
    matrix = result["matrix"]
    print(
        f"{name:<24} {np.trace(matrix):3}/{np.sum(matrix)} | F1 {result['f1']:.2%} | "
        f"flagged {matrix[0][1]:2} | missed {sum(matrix[1])-matrix[1][1]:2} | "
        f"Brier {result['brier']:.4f} | ECE {result['ece']:.2%}"
    )


def fit_scaled(x, y, penalty=10, title=2, difference=1, product=2):
    """Reweight feature groups for ridge, then fold the scaling into ordinary live weights."""
    width = (x.shape[1] - 2) // 3
    scale = np.repeat([title, difference, product, 10.0, 1.0], [width, width, width, 1, 1])
    centered = x * scale
    centered[:, -2] -= 5.5
    weights = ridge(centered, y, penalty) * scale
    # Symmetric targets use zero as the decision boundary. Preserve the live API.
    weights[-1] += USEFUL_CUTOFF - 0.55 * weights[-2]
    return weights


def candidates(rows, x):
    y = np.array([1.0 if r["expected"] == "useful" else -1.0 for r in rows])
    yield "scaled ridge", fit_scaled(x, y)
    for penalty in (1, 3, 10, 30):
        yield f"ridge {penalty}", ridge(x, y, penalty)

    yield "centered ridge", fit_scaled(x, y, penalty=3, title=1, product=1)

    # Pairs with identical titles isolate the effect of changing tasks.
    groups = defaultdict(dict)
    for i, row in enumerate(rows):
        groups[row["title"]][y[i]] = i
    pairs = [x[g[1]] - x[g[-1]] for g in groups.values() if len(g) == 2]
    for penalty in (3, 10, 30):
        yield f"pairs {penalty}", ridge(np.vstack((x, pairs)), np.r_[y, np.full(len(pairs), 2)], penalty)

    from sklearn.linear_model import LogisticRegression

    for c in (1, 10, 100):
        fit = LogisticRegression(C=c, max_iter=500, tol=1e-7).fit(x[:, :-1], y)
        # Preserve the live threshold and approximate ridge margin units.
        w = np.r_[fit.coef_[0], fit.intercept_] / 5
        w[-1] += USEFUL_CUTOFF
        yield f"logistic {c}", w


def final_report(rows, x, tuned_x):
    """Pair the frozen candidate with v3 and resample whole tasks."""
    original = np.load(V3, allow_pickle=False)
    actual = [SimpleNamespace(label=r["expected"], task=r["task"]) for r in rows]
    old = predict(rows, x, original, V3_CONFIDENCE)
    new = predict(rows, tuned_x, np.load(HEAD, allow_pickle=False), CONFIDENCE_WEIGHTS)
    start = 0
    for name in TEST + ("pooled",):
        if name == "pooled":
            start, end = 0, len(rows)
        else:
            end = start + len(read(name))
        for version, predictions in (("v3", old), ("v5", new)):
            result = metrics(actual[start:end], predictions[start:end])
            show(f"{name} {version}", result)
            print(result["matrix"])
        start = end
    print(f"Paired task bootstrap, lower 95% bound on F1 gain: {lower_bound(actual, new, old):.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=("bge", "mini", "gte"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--test", action="store_true", help="Compare the selected BGE fit to v3")
    args = parser.parse_args()
    train = [r for r in datasets(FIT) if r["expected"] != "neutral"]
    cal, dev = read("windows_fit"), datasets(DEV)
    if args.test and args.encoder != "bge":
        parser.error("--test requires bge")
    check_splits([train, cal, dev, *(read(n) for n in TEST)])
    if args.test:
        rows = datasets(TEST)
        original = encode_rows("bge", rows, args.download)
        return final_report(rows, original, encode_rows("bge", rows, False, tuned=True))
    matrix = encode_rows(args.encoder, train + cal + dev, args.download)
    x, cx, dx = np.split(matrix, [len(train), len(train) + len(cal)])
    if args.encoder == "bge":
        show("v3", evaluate(dev, dx, np.load(V3, allow_pickle=False), V3_CONFIDENCE))
    for name, weights in candidates(train, x):
        curve = calibration(cal, cx, weights)
        show(name, evaluate(dev, dx, weights, curve))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
