"""Reproduce the BGE v5 fit on CPU. No database access or network calls."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from threadpoolctl import threadpool_limits
from torch.nn.functional import binary_cross_entropy_with_logits, normalize
from transformers import AutoModel, AutoTokenizer

from ml.classifier import HEAD, MODEL, REVISION, features, model_folder
from ml.confidence import CONFIDENCE_WEIGHTS
from ml.experiment import read
from ml.selection import DEV, FIT, calibration, check_splits, datasets, evaluate, fit_scaled, show


def train():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    folder = model_folder(MODEL, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()
    last = model.encoder.layer[-1]
    del model.encoder.layer[-1]

    fit = [r for r in datasets(FIT) if r["expected"] != "neutral"]
    cal, dev = read("windows_fit"), datasets(DEV)
    check_splits([fit, cal, dev])
    rows = fit + cal + dev
    texts = list(dict.fromkeys(r[key] for r in rows for key in ("task", "title")))
    index = {text: i for i, text in enumerate(texts)}
    pairs = torch.tensor([[index[r["task"]], index[r["title"]]] for r in rows])
    targets = torch.tensor([float(r["expected"] == "useful") for r in fit])

    # Cache frozen layers once. Only fit pairs enter the optimizer.
    tokens = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        hidden = torch.cat([
            model(**{k: v[i:i + 32] for k, v in tokens.items()}).last_hidden_state
            for i in range(0, len(texts), 32)
        ])
    mask = (1.0 - tokens.attention_mask[:, None, None, :]) * -10000.0
    del model

    def encode(ids):
        output = last(hidden[ids], attention_mask=mask[ids])[0]
        return normalize(output[:, 0])

    optimizer = torch.optim.AdamW(last.parameters(), lr=3e-5)
    for epoch in range(4):
        if epoch:
            last.train()
            for ids in torch.randperm(len(fit)).split(32):
                a, b = encode(pairs[ids].flatten()).reshape(len(ids), 2, -1).unbind(1)
                logits = 20 * ((a * b).sum(-1) - 0.55)
                loss = binary_cross_entropy_with_logits(logits, targets[ids])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        last.eval()
        with torch.no_grad():
            vectors = torch.cat([encode(ids) for ids in torch.arange(len(texts)).split(64)])
        matrix = np.stack([features(a, b) for a, b in vectors[pairs].numpy()])
        x, cx, dx = np.split(matrix, [len(fit), len(fit) + len(cal)])
        weights = fit_scaled(x, targets.numpy().astype(float) * 2 - 1, penalty=3)
        curve = calibration(cal, cx, weights)
        show(f"epoch {epoch}", evaluate(dev, dx, weights, curve))
    return last.state_dict(), weights, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new directory instead of verifying v5")
    args = parser.parse_args()
    layer, weights, curve = train()
    print("Confidence coefficients", curve.tolist())
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        save_file(layer, args.output / HEAD.with_suffix(".safetensors").name)
        np.save(args.output / HEAD.name, weights, allow_pickle=False)
        np.save(args.output / "confidence.npy", curve, allow_pickle=False)
        return
    expected = load_file(HEAD.with_suffix(".safetensors"))
    torch.testing.assert_close(layer, expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(weights, np.load(HEAD, allow_pickle=False), atol=1e-5)
    np.testing.assert_allclose(curve, CONFIDENCE_WEIGHTS, atol=1e-5)
    print("Verified v5 layer, classifier and confidence coefficients.")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
