"""Fit confidence on synthetic windows and compare on unseen tasks. Never writes weights."""

import numpy as np

from ml.classifier import HEAD, decision, features
from ml.experiment import embeddings, read
from ml.predictions import CONFIDENCE_WEIGHTS, model_confidence


def examples(rows, vectors, weights):
    """Use the frozen live decision, excluding rule-based neutral predictions."""
    samples = []
    for row in rows:
        values = features(vectors[row["task"]], vectors[row["title"]])
        guess, margin = decision(row["app"], row["title"], values, weights)
        if margin is not None:
            samples.append((margin, guess == row["expected"]))
    return np.array(samples).T


def fit_confidence(margin, correct):
    """Fit regularized logistic regression on distance and predicted class."""
    x = np.column_stack((np.ones(len(margin)), abs(margin), margin >= 0))
    weights = np.zeros(3)
    # Newton steps with unit L2 penalty keep the fit finite even for perfect groups.
    for _ in range(12):
        probability = 1 / (1 + np.exp(-x @ weights))
        gradient = x.T @ (probability - correct) + weights
        curvature = probability * (1 - probability)
        hessian = x.T @ (curvature[:, None] * x) + np.eye(3)
        weights -= np.linalg.solve(hessian, gradient)
    return weights


def report(name, scores, correct):
    """Brier measures squared probability error. ECE combines ten-point bins."""
    error = scores - correct
    bins = (scores * 10).astype(int)
    ece = 0
    for band in np.unique(bins):
        selected = bins == band
        ece += abs(error[selected].sum()) / len(scores)
        print(f"{scores[selected].mean():.1%} predicted, {correct[selected].mean():.1%} observed "
              f"({selected.sum()} windows)")
    print(f"{name}: Brier {np.mean(error**2):.4f}, ECE {ece:.2%}")


def compare(margin, correct):
    """Evaluate the exact old and new scores on the same decisions."""
    old = np.select([abs(margin) < 0.2, abs(margin) < 0.5], [64/98, 150/162], 248/253)
    new = np.array([model_confidence(value) for value in margin])
    print(f"Scored {len(correct)} windows, accuracy {correct.mean():.1%}")
    report("Previous", old, correct)
    report("Current", new, correct)


if __name__ == "__main__":
    train, test, audit = map(read, ("windows_fit", "windows_test", "audit"))
    for field in ("task", "title"):
        assert not {r[field] for r in train} & {r[field] for r in test}
    vectors = embeddings(train + test + audit)
    weights = np.load(HEAD, allow_pickle=False)
    fitted = fit_confidence(*examples(train, vectors, weights))
    print("Fitted coefficients", fitted)
    np.testing.assert_allclose(fitted, CONFIDENCE_WEIGHTS, atol=1e-5)
    for name, rows in [("New test", test), ("Earlier audit", audit)]:
        print(name)
        compare(*examples(rows, vectors, weights))
