"""Compare the shipped classifier with the retrained one without touching attune.db."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from ml.benchmark import matrices
from ml.calibrate import examples
from ml.classifier import HEAD, USEFUL_CUTOFF, decision, features
from ml.confidence import CONFIDENCE_WEIGHTS, fit_confidence, model_confidence
from ml.evaluation import metrics
from ml.experiment import TRAINING_SETS, embeddings, read
from ml.fitting import ridge

CANDIDATE = Path(__file__).with_name("activity-v2.npz")
CHECKS = ("windows_test", "audit", "field_check")


def training_rows():
    """A title can be useful for one task and distracting for another."""
    original = [r for name in TRAINING_SETS for r in read(name) if r["expected"] != "neutral"]
    extra = read("switches")
    return original, extra


def rebuild(base):
    """Fit a new decision layer, then calibrate it on separate windows."""
    original, extra = training_rows()
    rows = original + extra
    calibration = read("windows_fit")
    vectors = embeddings(rows + calibration)
    x = np.stack([features(vectors[r["task"]], vectors[r["title"]]) for r in rows])
    y = np.array([1 if r["expected"] == "useful" else -1 for r in rows])

    # The switch sets reuse titles. Give them half weight, then give each
    # previous mistake 50% more influence. Ridge squares the scaled residual.
    importance = np.ones(len(rows))
    importance[len(original) :] = 0.5
    mistakes = (x @ base >= USEFUL_CUTOFF) != (y > 0)
    importance[mistakes] *= 1.5
    scale = np.sqrt(importance)
    weights = ridge(x * scale[:, None], y * scale, 10)

    margins, correct = examples(calibration, vectors, weights)
    confidence = fit_confidence(margins, correct, prior=CONFIDENCE_WEIGHTS, penalty=20)
    return weights, confidence


def report(rows, x, weights, coefficients):
    """Count all decisions for accuracy, and only rated decisions for calibration."""
    guesses = []
    for row, vector in zip(rows, x, strict=True):
        label, margin = decision(row["app"], row["title"], vector, weights)
        guesses.append((label, model_confidence(margin, coefficients)))
    # Use the same class ordering and calibration buckets as the live release check.
    result = metrics([SimpleNamespace(label=r["expected"]) for r in rows], guesses)
    correct = np.trace(result["matrix"])
    missed = sum(
        r["expected"] == "distracting" and label != "distracting"
        for r, (label, _) in zip(rows, guesses, strict=True)
    )
    return (
        f"{correct}/{len(rows)} right, missed distractions: {missed}, "
        f"{result['ece']:.2%} calibration error"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Refit v2 and verify both saved arrays")
    args = parser.parse_args()
    base = np.load(HEAD, allow_pickle=False)
    with np.load(CANDIDATE, allow_pickle=False) as data:
        weights, confidence = data["weights"], data["confidence"]
    if args.rebuild:
        fitted, coefficients = rebuild(base)
        np.testing.assert_allclose(fitted, weights, atol=1e-5)
        np.testing.assert_allclose(coefficients, confidence, atol=1e-5)
        print("Rebuilt v2 matches the saved classifier.")
    for name, (rows, x, _) in zip(CHECKS, matrices(CHECKS), strict=True):
        print(name)
        print("  v1", report(rows, x, base, CONFIDENCE_WEIGHTS))
        print("  v2", report(rows, x, weights, confidence))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
