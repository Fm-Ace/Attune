"""Reproduce the v5 to v9 BGE activity classifier on CPU. No database access or network calls"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from threadpoolctl import threadpool_limits
from torch.nn.functional import binary_cross_entropy_with_logits, normalize
from transformers import AutoModel, AutoTokenizer

from ml.classifier import MODEL, REVISION, V5, V7, V8, V9, features, model_folder
from ml.confidence import V5_CONFIDENCE, V7_CONFIDENCE, V8_CONFIDENCE, V9_CONFIDENCE
from ml.research.experiment import read
from ml.research.selection import (
    DEV,
    FIT,
    TEST,
    V7_FIT,
    V8_FIT,
    V9_FIT,
    calibration,
    check_splits,
    datasets,
    evaluate,
    fit_scaled,
    show,
)


def train(version):
    extend = version == 6
    fit_sets = {5: FIT, 6: FIT, 7: V7_FIT, 8: V8_FIT, 9: V9_FIT}[version]
    epochs = {5: 3, 6: 3, 7: 6, 8: 4, 9: 2}[version]
    torch.manual_seed(42)
    torch.set_num_threads(4)
    folder = model_folder(MODEL, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()
    last = model.encoder.layer[-1]
    if version != 5:
        start = {6: V5, 7: V5, 8: V7, 9: V8}[version]
        last.load_state_dict(load_file(start.with_suffix(".safetensors")))
    del model.encoder.layer[-1]

    fit = []
    sample_weight = []
    for name in fit_sets:
        rows = [r for r in read(name) if r["expected"] != "neutral"]
        fit.extend(rows)
        # Intent deliberately overrepresents closely related diversions.
        sample_weight.extend([0.2 if name == "intent" else 1.0] * len(rows))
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
        hidden = torch.cat(
            [
                model(**{k: v[i : i + 32] for k, v in tokens.items()}).last_hidden_state
                for i in range(0, len(texts), 32)
            ]
        )
    mask = (1.0 - tokens.attention_mask[:, None, None, :]) * -10000.0
    del model

    def encode(ids):
        output = last(hidden[ids], attention_mask=mask[ids])[0]
        return normalize(output[:, 0])

    optimizer = torch.optim.AdamW(last.parameters(), lr=3e-5 if version == 5 else 1e-5)
    best = float("inf")
    candidate = None
    for epoch in range(epochs + 1):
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
            x,
            targets.numpy().astype(float) * 2 - 1,
            penalty={5: 3, 6: 3, 7: 6, 8: 9, 9: 9}[version],
            difference=0.5 if version >= 7 else 1,
            sample_weight=sample_weight if version == 9 else None,
        )
        if version >= 8:
            # Require slightly stronger evidence before calling a window useful.
            weights[-1] -= 0.04
        if version == 9:
            # Keep most of the previous head while adapting to the updated encoder.
            weights = 0.75 * np.load(V8, allow_pickle=False) + 0.25 * weights
            weights[-1] -= 0.02
        curve = calibration(cal, cx, weights, penalty=2 if version == 9 else 1)
        result = evaluate(dev, dx, weights, curve)
        show(f"epoch {epoch}", result)
        if extend and epoch and result["brier"] < best:
            best = result["brier"]
            candidate = epoch, tx.copy(), weights, curve, deepcopy(last.state_dict())
    if extend:
        if candidate is None:
            raise ValueError("No finite development Brier score.")
        epoch, tx, weights, curve, layer = candidate
        show(f"test epoch {epoch}", evaluate(test, tx, weights, curve))
        for name in TEST:
            group = read(name)
            show(name, evaluate(group, tx[: len(group)], weights, curve))
            tx = tx[len(group) :]
        return layer, weights, curve
    return last.state_dict(), weights, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Write a new directory instead of verifying the bundled weights"
    )
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument(
        "--extend", dest="version", action="store_const", const=6, help="Select the v6 candidate"
    )
    versions.add_argument("--v5", dest="version", action="store_const", const=5, help="Rebuild v5")
    versions.add_argument("--v7", dest="version", action="store_const", const=7, help="Rebuild v7")
    versions.add_argument("--v8", dest="version", action="store_const", const=8, help="Rebuild v8")
    parser.set_defaults(version=9)
    args = parser.parse_args()
    head = {5: V5, 6: Path("activity-v6.npy"), 7: V7, 8: V8, 9: V9}[args.version]
    layer, weights, curve = train(args.version)
    print("Confidence coefficients", curve.tolist())
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        save_file(layer, args.output / head.with_suffix(".safetensors").name)
        np.save(args.output / head.name, weights, allow_pickle=False)
        np.save(args.output / "confidence.npy", curve, allow_pickle=False)
        return
    if args.version == 6:  # No bundled v6 checkpoint.
        return
    expected = load_file(head.with_suffix(".safetensors"))
    torch.testing.assert_close(layer, expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(weights, np.load(head, allow_pickle=False), atol=1e-5)
    reference = {5: V5_CONFIDENCE, 7: V7_CONFIDENCE, 8: V8_CONFIDENCE, 9: V9_CONFIDENCE}
    np.testing.assert_allclose(curve, reference[args.version], atol=1e-5)
    print(f"Verified {head.stem} layer, classifier and confidence coefficients.")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
