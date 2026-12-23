"""Rebuild the v11 or v13 scoring layer from its frozen predecessor and labeled CSV files"""

import argparse

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

from ml.classifier import (
    MODEL,
    PAIR_HEAD,
    PAIR_V13,
    REVISION,
    V10,
    V11,
    V12,
    V13,
    load_classifier,
    model_folder,
)
from ml.confidence import V11_CONFIDENCE, V13_CONFIDENCE, fit_confidence, fit_v11_confidence
from ml.pair import load_pair_model
from ml.research.calibrate import examples
from ml.research.selection import DEV, V11_FIT, V13_FIT, check_splits, datasets, read


def refit(x, targets, initial, penalty=500, sample_weight=1.0):
    """Regularize toward the existing MiniLM head, including its bias."""

    def objective(weights):
        logits = x @ weights
        delta = weights - initial
        loss = np.sum(sample_weight * (np.logaddexp(0, logits) - targets * logits))
        gradient = x.T @ (sample_weight * (expit(logits) - targets))
        return loss + penalty / 2 * np.sum(delta**2), gradient + penalty * delta

    result = minimize(objective, initial, method="L-BFGS-B", jac=True, options={"ftol": 1e-12})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


@torch.inference_mode()
def train(v13=False):
    torch.set_num_threads(4)
    rows, importance = [], []
    for name in V13_FIT if v13 else V11_FIT:
        group = [r for r in read(name) if r["expected"] != "neutral"]
        rows.extend(group)
        # Repeated wording in the 5,000 generated pairs can dominate the refit.
        importance.extend([0.1 if name == "diverse" else 1.0] * len(group))
    cal = read("windows_fit")
    check_splits([rows, cal, datasets(DEV)])
    tokenizer = AutoTokenizer.from_pretrained(model_folder(MODEL, REVISION), local_files_only=True)
    model = load_pair_model(V12 if v13 else V10)
    x = np.ones((len(rows), model.config.hidden_size + 1))
    for start in range(0, len(rows), 48):
        batch = rows[start : start + 48]
        tokens = tokenizer(
            [r["task"] for r in batch],
            [r["title"] for r in batch],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        x[start : start + len(batch), :-1] = model.bert(**tokens).pooler_output.numpy()

    initial = np.r_[model.classifier.weight.numpy()[0], model.classifier.bias.numpy()].astype(float)
    targets = np.array([r["expected"] == "useful" for r in rows], dtype=float)
    pair = refit(x, targets, initial, sample_weight=np.asarray(importance))
    np.testing.assert_allclose(
        pair, np.load(PAIR_V13 if v13 else PAIR_HEAD, allow_pickle=False), atol=1e-5
    )

    head = V13 if v13 else V11
    weights = np.load(V12 if v13 else V10, allow_pickle=False)
    if v13:
        # Adjust centered cosine by +0.1 and lower the intercept by 0.02.
        weights[-2] += 0.1
        weights[-1] -= 0.1 * 0.55 + 0.02
    else:
        weights[-1] += 0.015
    np.testing.assert_allclose(weights, np.load(head, allow_pickle=False), atol=1e-8)
    classifier = load_classifier(head=head)
    samples = examples(cal, classifier.vector, weights)
    curve = fit_confidence(*samples) * 1.15 if v13 else fit_v11_confidence(*samples)
    np.testing.assert_allclose(curve, V13_CONFIDENCE if v13 else V11_CONFIDENCE, atol=1e-5)
    print(f"Verified {head.stem} on {len(rows)} training pairs and {len(cal)} calibration windows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v13", action="store_true")
    with threadpool_limits(limits=1, user_api="blas"):
        train(parser.parse_args().v13)
