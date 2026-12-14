"""Run from the project folder with python -m ml.compare gte or leaf."""

import csv
import sys
import time
from pathlib import Path

import psutil

from ml.classifier import label, load_encoder, load_similarity


def load_leaf():
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from torch.nn.functional import cosine_similarity

    folder = Path(snapshot_download("MongoDB/mdbr-leaf-mt",
                                    revision="1ed41b22ce166d66c24f88ebfc340e1f03adb20f",
                                    allow_patterns=["*.json", "vocab.txt", "*.safetensors"]))
    encode = load_encoder(folder)
    weights = load_file(folder / "2_Dense/model.safetensors")["linear.weight"]

    def similarity(task, title):
        query = encode("Represent this sentence for searching relevant passages: " + task)
        return float(cosine_similarity(weights @ query, weights @ encode(title), dim=0))

    return similarity


def examples(filename, similarity):
    with Path(__file__).with_name(filename).open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            yield row, similarity(row["task"], row["title"])


def correct(cases, cutoff):
    return sum(label(row["app"], row["title"], score, cutoff) == row["expected"]
               for row, score in cases)


if __name__ == "__main__":
    similarity = {"gte": load_similarity, "leaf": load_leaf}[sys.argv[1]]()
    training = list(examples("calibration.csv", similarity))
    # Keep the original threshold if it ties for first place.
    cutoff = max([0.78] + [n / 100 for n in range(101)], key=lambda c: correct(training, c))
    print("Cutoff", cutoff, "Calibration", correct(training, cutoff), flush=True)
    start = time.process_time()
    cases = list(examples("check.csv", similarity))
    seconds = (time.process_time() - start) / len(cases)
    print("Correct", correct(cases, cutoff), "of", len(cases))
    for row, score in cases:
        guess = label(row["app"], row["title"], score, cutoff)
        if guess != row["expected"]:
            print(row["title"], row["expected"], "predicted", guess)
    print("CPU ms per row", seconds * 1000, "Peak MiB", psutil.Process().memory_info().peak_wset / 2**20)
