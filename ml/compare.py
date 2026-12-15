"""Compare encoders on the same activities, with separate calibration data."""

import csv
import argparse
import time
from collections import Counter
from pathlib import Path

import psutil  # Measure the Python process's peak memory on Windows.

from ml.classifier import MODEL, REVISION, label, load_similarity, model_folder

MODELS = {
    "leaf": ("MongoDB/mdbr-leaf-mt", "1ed41b22ce166d66c24f88ebfc340e1f03adb20f"),
    "gte": ("thenlper/gte-small", "17e1f347d17fe144873b1201da91788898c639cd"),
    "mini": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "bge": (MODEL, REVISION),
    "marco6": ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "marco12": ("cross-encoder/ms-marco-MiniLM-L12-v2", "7b0235231ca2674cb8ca8f022859a6eba2b1c968"),
}


def load_reranker(folder):
    """Score a task and title together using a local MS MARCO model."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(1)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)

    @torch.inference_mode()
    def score(task, title):
        inputs = tokenizer(task, title, return_tensors="pt", max_length=128, truncation=True)
        # Spread the logits across the threshold grid. This isn't a probability.
        return float(torch.sigmoid(model(**inputs).logits[0, 0] / 4))

    return score


def examples(filename, similarity):
    """Score each example once so different cutoffs can reuse the result."""
    with Path(__file__).with_name(filename).open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            yield row, similarity(row["task"], row["title"])


def correct(cases, cutoff):
    """Count how many labels match the CSV at this cutoff."""
    return sum(label(row["app"], row["title"], score, cutoff) == row["expected"]
               for row, score in cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("--folder", type=Path, help="Use a local model directory instead of downloading")
    args = parser.parse_args()
    model, revision = MODELS[args.name]
    folder = args.folder or model_folder(model, revision, download=True)
    if args.name.startswith("marco"):
        similarity = load_reranker(folder)
    else:
        similarity = load_similarity(model, revision, folder)
    training = list(examples("workflows.csv", similarity))
    cutoff = max([n / 100 for n in range(101)], key=lambda c: correct(training, c))
    print("Cutoff", cutoff, "Calibration", correct(training, cutoff), flush=True)
    start = time.process_time()
    cases = list(examples("holdout.csv", similarity))
    seconds = (time.process_time() - start) / len(cases)
    print("Correct", correct(cases, cutoff), "of", len(cases))
    counts = Counter((row["expected"], label(row["app"], row["title"], score, cutoff))
                     for row, score in cases)
    assert len(cases) == 100 and {row["expected"] for row, _ in cases} == {"useful", "neutral", "distracting"}
    print(counts)
    scores = []
    for name in ("useful", "neutral", "distracting"):
        total = sum(pair.count(name) * count for pair, count in counts.items())
        scores.append(2 * counts[name, name] / total)
    print("Macro F1", sum(scores) / len(scores))
    print("CPU ms per row", seconds * 1000, "Peak MiB", psutil.Process().memory_info().peak_wset / 2**20)
