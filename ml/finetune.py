"""Reproduce the BGE activity classifier on CPU. No database access or network calls."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from threadpoolctl import threadpool_limits
from torch.nn.functional import binary_cross_entropy_with_logits, normalize
from transformers import AutoModel, AutoTokenizer

from ml.classifier import HEAD, MODEL, REVISION, V5, features, model_folder
from ml.confidence import CONFIDENCE_WEIGHTS, V5_CONFIDENCE
from ml.experiment import read
from ml.selection import DEV, FIT, TEST, V7_FIT, calibration, check_splits, datasets, evaluate, fit_scaled, show


def train(*, extend=False, v5=False):
    v7 = not (v5 or extend)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    folder = model_folder(MODEL, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()
    last = model.encoder.layer[-1]
    if not v5:
        last.load_state_dict(load_file(V5.with_suffix(".safetensors")))
    del model.encoder.layer[-1]

    fit = [r for r in datasets(V7_FIT if v7 else FIT) if r["expected"] != "neutral"]
    cal, dev = read("windows_fit"), datasets(DEV)
    test = datasets(TEST) if extend else []
    check_splits([fit, cal, dev, test])
    rows = fit + cal + dev + test
    texts = list(dict.fromkeys(r[key] for r in rows for key in ("task", "title")))
    index = {text: i for i, text in enumerate(texts)}
    pairs = torch.tensor([[index[r["task"]], index[r["title"]]] for r in rows])
    targets = torch.tensor([float(r["expected"] == "useful") for r in fit])

    # The first 11 layers never change. Cache their outputs for each unique string.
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

    optimizer = torch.optim.AdamW(last.parameters(), lr=3e-5 if v5 else 1e-5)
    best = float("inf")
    candidate = None
    for epoch in range(7 if v7 else 4):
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
        x, cx, dx, tx = np.split(matrix, [len(fit), len(fit) + len(cal), len(rows) - len(test)])
        weights = fit_scaled(
            x, targets.numpy().astype(float) * 2 - 1,
            penalty=6 if v7 else 3, difference=0.5 if v7 else 1,
        )
        curve = calibration(cal, cx, weights)
        result = evaluate(dev, dx, weights, curve)
        show(f"epoch {epoch}", result)
        if extend and epoch and result["brier"] < best:
            best = result["brier"]
            candidate = epoch, tx.copy(), weights, curve
    if extend:
        if candidate is None:
            raise ValueError("No finite development Brier score.")
        epoch, tx, weights, curve = candidate
        show(f"test epoch {epoch}", evaluate(test, tx, weights, curve))
        for name in TEST:
            group = read(name)
            show(name, evaluate(group, tx[:len(group)], weights, curve))
            tx = tx[len(group):]
        return
    return last.state_dict(), weights, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new directory instead of verifying the bundled weights")
    parser.add_argument("--extend", action="store_true", help="Try three more epochs from v5 in memory")
    parser.add_argument("--v5", action="store_true", help="Reproduce v5 from the base encoder")
    args = parser.parse_args()
    if args.extend:
        if args.output or args.v5:
            parser.error("--extend is an evaluation only")
        return train(extend=True)
    head = V5 if args.v5 else HEAD
    layer, weights, curve = train(v5=args.v5)
    print("Confidence coefficients", curve.tolist())
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        save_file(layer, args.output / head.with_suffix(".safetensors").name)
        np.save(args.output / head.name, weights, allow_pickle=False)
        np.save(args.output / "confidence.npy", curve, allow_pickle=False)
        return
    expected = load_file(head.with_suffix(".safetensors"))
    torch.testing.assert_close(layer, expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(weights, np.load(head, allow_pickle=False), atol=1e-5)
    np.testing.assert_allclose(curve, V5_CONFIDENCE if args.v5 else CONFIDENCE_WEIGHTS, atol=1e-5)
    print(f"Verified {head.stem} layer, classifier and confidence coefficients.")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
