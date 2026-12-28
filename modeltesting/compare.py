"""Report uncertainty in the accuracy gap versus the first-round BGE challenger."""

import json
from pathlib import Path

import numpy as np

from modeltesting.bench import examples


def interval(candidate, reference):
    # Repeated windows within a task should move together in a resample.
    tasks = [row["task"] for row in examples("fresh")]
    delta = np.asarray(candidate) - np.asarray(reference)
    if delta.shape != (len(tasks),):
        raise ValueError("Mismatched holdout")
    means = [delta[np.array(tasks) == task].mean() for task in dict.fromkeys(tasks)]
    draws = np.random.default_rng(42).choice(means, size=(10000, len(means)))
    return np.quantile(draws.mean(1), [0.025, 0.975])


if __name__ == "__main__":
    path = Path(__file__).parent / "cache" / "round2" / "final.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    reference = next(row for row in rows if row["model"] == "BAAI/bge-base-en-v1.5")
    for row in rows:
        low, high = interval(row["correct"], reference["correct"])
        print(
            f"{row['model']}  {row['accuracy']:.2%} accuracy  {row['ece']:.2%} ECE  gap vs BGE (95%): {low:+.1%} to {high:+.1%}"
        )
