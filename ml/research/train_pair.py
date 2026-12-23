"""Reproduce the v10 pair model and verify the saved classifier offline"""

import argparse

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.classifier import PAIR, V9, V10, model_folder
from ml.confidence import V10_CONFIDENCE
from ml.pair import BASE, BASE_REVISION
from ml.research.selection import DEV, V10_FIT, calibration, check_splits, datasets, encode_rows, read


def train(download=False):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    folder = model_folder(BASE, BASE_REVISION, download)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    )
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    fit = [r for r in datasets(V10_FIT) if r["expected"] != "neutral"]
    cal, dev = read("windows_fit"), datasets(DEV)
    check_splits([fit, cal, dev])
    rows = fit + cal + dev
    tokens = tokenizer(
        [r["task"] for r in rows],
        [r["title"] for r in rows],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    targets = torch.tensor([float(r["expected"] == "useful") for r in fit])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    for epoch in range(3):
        model.train()
        for ids in torch.randperm(len(fit)).split(32):
            logits = model(**{k: v[ids] for k, v in tokens.items()}).logits.flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets[ids])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(f"Completed epoch {epoch + 1}")

    saved = load_file(PAIR / "model.safetensors")
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor.half(), saved[name])
    # Reuse the shipped precision and the same feature order as live inference.
    x = encode_rows("bge", cal, False, tuned=True, head=V10)
    base = np.load(V9, allow_pickle=False)
    # Add 0.06 times the raw pair logit, reducing the influence of cosine.
    weights = np.insert(base, -2, 0.3)
    weights[-2] -= 1
    weights[-1] += 0.55 + 0.08
    np.testing.assert_allclose(weights, np.load(V10, allow_pickle=False), atol=1e-8)
    curve = calibration(cal, x, weights, penalty=0.5) * 1.05
    np.testing.assert_allclose(curve, V10_CONFIDENCE, atol=1e-5)
    print("Verified v10 pair model, classifier and confidence coefficients.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Cache the pinned MiniLM starting weights"
    )
    train(parser.parse_args().download)
