"""Reproduce the confidence bands and check them on the separate audit set."""

from collections import defaultdict

import numpy as np

from ml.classifier import HEAD, decision, features
from ml.experiment import embeddings, fit, read
from ml.predictions import model_confidence


def measure(rows, vectors, weights, bands):
    """Count correct guesses in each confidence band, excluding neutral rules."""
    for row in rows:
        values = features(vectors[row["task"]], vectors[row["title"]])
        guess, margin = decision(row["app"], row["title"], values, weights)
        if margin is not None:
            bands[model_confidence(margin)].append(guess == row["expected"])


def report(name, bands):
    for score, hits in sorted(bands.items()):
        print(f"{name} {score:.0%}: {sum(hits)}/{len(hits)} correct ({np.mean(hits):.1%})")


if __name__ == "__main__":
    groups = [read(name) for name in (
        "workflows", "holdout", "unseen", "verification", "calibration", "check", "contrast"
    )]
    rows = [row for group in groups for row in group]
    audit = read("audit")
    vectors = embeddings(rows + audit)
    bands = defaultdict(list)
    for group in groups:
        # Keep every task and title in this fold out of its training data.
        tasks = {r["task"] for r in group}
        titles = {r["title"] for r in group}
        train = [r for r in rows if r["expected"] != "neutral"
                 and r["task"] not in tasks and r["title"] not in titles]
        measure(group, vectors, fit(train, vectors), bands)
    report("Cross-validation", bands)
    audit_bands = defaultdict(list)
    measure(audit, vectors, np.load(HEAD, allow_pickle=False), audit_bands)
    report("Audit", audit_bands)
