"""Compare encoders on the same activities, with separate calibration data."""

import csv
import sys
import time
from collections import Counter
from pathlib import Path

import psutil

from ml.classifier import MODEL, REVISION, label, load_similarity, model_folder

MODELS = {
    "leaf": (MODEL, REVISION),
    "gte": ("thenlper/gte-small", "17e1f347d17fe144873b1201da91788898c639cd"),
    "mini": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
}


def examples(filename, similarity):
    with Path(__file__).with_name(filename).open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            yield row, similarity(row["task"], row["title"])


def correct(cases, cutoff):
    return sum(label(row["app"], row["title"], score, cutoff) == row["expected"]
               for row, score in cases)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        sys.exit("Run python -m ml.compare leaf, gte or mini")
    model, revision = MODELS[sys.argv[1]]
    model_folder(model, revision, download=True)
    similarity = load_similarity(model, revision)
    training = list(examples("calibration.csv", similarity))
    # Keep the original threshold if it ties for first place.
    cutoff = max([0.78] + [n / 100 for n in range(101)], key=lambda c: correct(training, c))
    print("Cutoff", cutoff, "Calibration", correct(training, cutoff), flush=True)
    start = time.process_time()
    cases = list(examples("workflows.csv", similarity))
    seconds = (time.process_time() - start) / len(cases)
    print("Correct", correct(cases, cutoff), "of", len(cases))
    counts = Counter((row["expected"], label(row["app"], row["title"], score, cutoff))
                     for row, score in cases)
    assert sum(counts.values()) == 180
    print(counts)
    scores = []
    for name in ("useful", "neutral", "distracting"):
        total = sum(pair.count(name) * count for pair, count in counts.items())
        scores.append(2 * counts[name, name] / total)
    print("Macro F1", sum(scores) / len(scores))
    print("CPU ms per row", seconds * 1000, "Peak MiB", psutil.Process().memory_info().peak_wset / 2**20)
