"""Compare the shipped classifier with the retrained one without touching attune.db"""

import argparse
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from ml.classifier import ORIGINAL, USEFUL_CUTOFF, V3, decision, features
from ml.confidence import ORIGINAL_CONFIDENCE, V3_CONFIDENCE, fit_confidence, model_confidence
from ml.evaluation import metrics
from ml.fitting import adjust, ridge
from ml.research.benchmark import matrices, scored
from ml.research.calibrate import examples
from ml.research.experiment import TRAINING_SETS, embeddings, read

CANDIDATE = ORIGINAL.with_name("activity-v2.npz")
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

    margins, correct = examples(
        calibration, lambda task, title: features(vectors[task], vectors[title]), weights
    )
    confidence = fit_confidence(margins, correct, prior=ORIGINAL_CONFIDENCE, penalty=20)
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


def train_release(base):
    """Update v1 on the selection tasks and fit confidence on separate windows."""
    (rows, x, _), (calibration, cx, _) = matrices(("selection", "windows_fit"), tuned=False)
    rows, x = scored(rows, x, base)
    useful = np.array([row["expected"] == "useful" for row in rows])
    weights = adjust(base, x, useful, penalty=10)
    samples = []
    for row, vector in zip(calibration, cx, strict=True):
        guess, margin = decision(row["app"], row["title"], vector, weights)
        if margin is not None:
            samples.append((margin, guess == row["expected"]))
    return weights, fit_confidence(*np.array(samples).T)


def compare_sessions(base):
    """Treat the old release and task-switch tests as training data for v4."""
    release, switches, calibration, test = matrices(
        ("release", "field_check", "windows_fit", "sessions"), tuned=False
    )
    rows, x = scored(release[0] + switches[0], np.vstack((release[1], switches[1])), base)
    useful = np.array([row["expected"] == "useful" for row in rows])
    candidate = adjust(base, x, useful, penalty=100)

    # Use v3 predictions on the new training rows to avoid calibrating on
    # v4's own training errors. Only the separate calibration set uses v4.
    cal_rows, cx = scored(*calibration[:2], candidate)
    margins = np.r_[cx @ candidate, x @ base] - USEFUL_CUTOFF
    truth = np.r_[[row["expected"] == "useful" for row in cal_rows], useful]
    curve = fit_confidence(margins, (margins >= 0) == truth)
    print("v3", report(*test[:2], base, V3_CONFIDENCE))
    print("v4", report(*test[:2], candidate, curve))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="Refit v2 and v3 and verify both saved arrays"
    )
    parser.add_argument(
        "--sessions", action="store_true", help="Train v4 and compare with v3 on synthetic sessions"
    )
    args = parser.parse_args()
    if args.sessions and args.rebuild:
        parser.error("Run --sessions and --rebuild separately.")
    live = np.load(V3, allow_pickle=False)
    if args.sessions:
        return compare_sessions(live)
    base = np.load(ORIGINAL, allow_pickle=False)
    with np.load(CANDIDATE, allow_pickle=False) as data:
        weights, confidence = data["weights"], data["confidence"]
    if args.rebuild:
        fitted, coefficients = rebuild(base)
        np.testing.assert_allclose(fitted, weights, atol=1e-5)
        np.testing.assert_allclose(coefficients, confidence, atol=1e-5)
        fitted, coefficients = train_release(base)
        np.testing.assert_allclose(fitted, live, atol=1e-5)
        np.testing.assert_allclose(coefficients, V3_CONFIDENCE, atol=1e-5)
        print("Verified v2 and v3.")
    for name, (rows, x, _) in zip(
        (*CHECKS, "release"), matrices((*CHECKS, "release"), tuned=False), strict=True
    ):
        print(name)
        print("  v1", report(rows, x, base, ORIGINAL_CONFIDENCE))
        print("  v2", report(rows, x, weights, confidence))
        print("  v3", report(rows, x, live, V3_CONFIDENCE))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
