"""Fit candidate decision layers on public examples. Never open a user's database"""

import argparse
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from ml.classifier import (
    HEAD,
    USEFUL_CUTOFF,
    V3,
    V5,
    V7,
    decision,
    features,
    load_encoder,
    model_folder,
    uses_pair,
)
from ml.confidence import V3_CONFIDENCE, V5_CONFIDENCE, V7_CONFIDENCE, fit_confidence, model_confidence
from ml.evaluation import lower_bound, metrics, normalize
from ml.fitting import ridge
from ml.research.compare import MODELS
from ml.research.experiment import TRAINING_SETS, read

FIT = (*TRAINING_SETS, "selection", "switches", "context")
V7_FIT = (*FIT, "contrasts_v7")
V8_FIT = (*V7_FIT, "variety")
V9_FIT = (*V8_FIT, "intent")
V10_FIT = (*V9_FIT, "public")
V11_FIT = (*V10_FIT, "practical")
V12_FIT = (*V11_FIT, "diverse")
V13_FIT = (*V12_FIT, "context13")
DEV = ("windows_test", "field_check", "audit")
TEST = ("release", "sessions", "desktop")


def datasets(names):
    return [row for name in names for row in read(name)]


def check_splits(groups):
    """Generic navigation can repeat. No other title or task can cross a split."""
    for field in ("task", "title"):
        seen = set()
        for rows in groups:
            values = {normalize(r[field]) for r in rows if field == "task" or r["expected"] != "neutral"}
            if values & seen:
                raise ValueError(f"Overlapping {field}: {values & seen}")
            seen.update(values)


def encode_rows(name, rows, download, *, tuned=False, head=HEAD):
    if tuned and uses_pair(head):
        from ml.classifier import load_classifier

        classifier = load_classifier(head=head)
        timings = []
        values = []
        for row in rows:
            start = time.perf_counter()
            values.append(classifier.vector(row["task"], row["title"]))
            timings.append((time.perf_counter() - start) * 1000)
        print(
            f"Per window including cache hits: median {np.median(timings):.2f} ms, "
            f"p95 {np.percentile(timings, 95):.2f} ms, RSS {psutil.Process().memory_info().rss / 2**20:.0f} MiB"
        )
        return np.stack(values)

    model, revision = MODELS[name]
    folder = Path(model_folder(model, revision, download))
    encode = load_encoder(folder, use_cls=name == "bge", tuned=tuned, head=head)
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


def calibration(rows, x, weights, *, penalty=1.0):
    samples = []
    for row, vector in zip(rows, x, strict=True):
        label, margin = decision(row["app"], row["title"], vector, weights)
        if margin is not None:
            samples.append((margin, label == row["expected"]))
    return fit_confidence(*np.array(samples).T, penalty=penalty)


def predict(rows, x, weights, curve):
    predictions = []
    for row, vector in zip(rows, x, strict=True):
        label, margin = decision(row["app"], row["title"], vector, weights)
        predictions.append((label, model_confidence(margin, curve)))
    return predictions


def evaluate(rows, x, weights, curve):
    return metrics(
        [SimpleNamespace(label=r["expected"]) for r in rows], predict(rows, x, weights, curve)
    )


def show(name, result):
    matrix = result["matrix"]
    print(
        f"{name:<24} {np.trace(matrix):3}/{np.sum(matrix)} | F1 {result['f1']:.2%} | "
        f"flagged {matrix[0][1]:2} | missed {sum(matrix[1]) - matrix[1][1]:2} | "
        f"Brier {result['brier']:.4f} | ECE {result['ece']:.2%}"
    )


def fit_scaled(x, y, penalty=10, title=2, difference=1, product=2, sample_weight=None):
    """Reweight feature groups for ridge, then fold the scaling into ordinary live weights."""
    width = (x.shape[1] - 2) // 3
    scale = np.repeat([title, difference, product, 10.0, 1.0], [width, width, width, 1, 1])
    centered = x * scale
    centered[:, -2] -= 5.5
    if sample_weight is not None:
        root = np.sqrt(sample_weight)
        centered *= root[:, None]
        y = y * root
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


def final_report(rows, x, tuned_x, *, legacy=False):
    """Compare the saved versions and resample whole tasks."""
    baseline, reference, versions = (
        (V3, V3_CONFIDENCE, ("v3", "v5")) if legacy else (V5, V5_CONFIDENCE, ("v5", "v7"))
    )
    original = np.load(baseline, allow_pickle=False)
    actual = [SimpleNamespace(label=r["expected"], task=r["task"]) for r in rows]
    old = predict(rows, x, original, reference)
    candidate, curve = (V5, V5_CONFIDENCE) if legacy else (V7, V7_CONFIDENCE)
    new = predict(rows, tuned_x, np.load(candidate, allow_pickle=False), curve)
    # Keep the fresh tasks separate so the historical denominator stays fixed.
    groups = {}
    end = 0
    for name in TEST:
        start = end
        end += len(read(name))
        groups[name] = slice(start, end)
    groups["pooled"] = slice(end)
    if not legacy:
        groups["fresh"] = slice(end, None)
    for name, group in groups.items():
        for version, predictions in zip(versions, (old, new), strict=True):
            result = metrics(actual[group], predictions[group])
            show(f"{name} {version}", result)
            print(result["matrix"])
    bound = lower_bound(actual[:end], new[:end], old[:end])
    print(f"Pooled task bootstrap, lower 95% bound on F1 gain: {bound:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=("bge", "mini", "gte"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--test", action="store_true", help="Compare the selected BGE fit to v3")
    parser.add_argument(
        "--v7", action="store_true", help="Compare v5 and v7 on existing and fresh tasks"
    )
    args = parser.parse_args()
    train = [r for r in datasets(FIT) if r["expected"] != "neutral"]
    cal, dev = read("windows_fit"), datasets(DEV)
    if (args.test or args.v7) and args.encoder != "bge":
        parser.error("Saved models require bge")
    check_splits([train, cal, dev, *(read(n) for n in TEST)])
    if args.v7:
        if args.test:
            parser.error("Choose either --test or --v7.")
        check_splits([datasets(V7_FIT), cal, dev, datasets(TEST), read("fresh")])
        rows = datasets((*TEST, "fresh"))
        original = encode_rows("bge", rows, args.download, tuned=True, head=V5)
        return final_report(rows, original, encode_rows("bge", rows, False, tuned=True, head=V7))
    if args.test:
        rows = datasets(TEST)
        original = encode_rows("bge", rows, args.download)
        return final_report(
            rows, original, encode_rows("bge", rows, False, tuned=True, head=V5), legacy=True
        )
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
