"""Rebuild the v11 scoring layer from the frozen v10 model and labeled CSV files."""

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.classifier import HEAD, MODEL, PAIR, PAIR_HEAD, REVISION, V10, load_classifier, model_folder
from ml.calibrate import examples
from ml.confidence import CONFIDENCE_WEIGHTS, fit_v11_confidence
from ml.selection import DEV, V11_FIT, check_splits, datasets, read


def refit(x, targets, initial, penalty=500):
    """Regularize toward the existing MiniLM head, including its bias."""
    def objective(weights):
        logits = x @ weights
        delta = weights - initial
        loss = np.logaddexp(0, logits).sum() - targets @ logits
        gradient = x.T @ (expit(logits) - targets)
        return loss + penalty / 2 * np.sum(delta**2), gradient + penalty * delta

    result = minimize(objective, initial, method="L-BFGS-B", jac=True, options={"ftol": 1e-12})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


@torch.inference_mode()
def train():
    torch.set_num_threads(4)
    rows = [r for r in datasets(V11_FIT) if r["expected"] != "neutral"]
    cal = read("windows_fit")
    check_splits([rows, cal, datasets(DEV)])
    tokenizer = AutoTokenizer.from_pretrained(model_folder(MODEL, REVISION), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        PAIR, local_files_only=True, use_safetensors=True
    ).eval()
    x = np.ones((len(rows), model.config.hidden_size + 1))
    for start in range(0, len(rows), 48):
        batch = rows[start:start + 48]
        tokens = tokenizer(
            [r["task"] for r in batch], [r["title"] for r in batch],
            padding=True, truncation=True, max_length=128, return_tensors="pt",
        )
        x[start:start + len(batch), :-1] = model.bert(**tokens).pooler_output.numpy()

    initial = np.r_[model.classifier.weight.numpy()[0], model.classifier.bias.numpy()].astype(float)
    targets = np.array([r["expected"] == "useful" for r in rows], dtype=float)
    pair = refit(x, targets, initial)
    np.testing.assert_allclose(pair, np.load(PAIR_HEAD, allow_pickle=False), atol=1e-5)

    # A small shift toward useful offsets false alarms after refitting MiniLM.
    weights = np.load(V10, allow_pickle=False)
    weights[-1] += 0.015
    np.testing.assert_allclose(weights, np.load(HEAD, allow_pickle=False), atol=1e-8)
    classifier = load_classifier()
    curve = fit_v11_confidence(*examples(cal, classifier.vector, weights))
    np.testing.assert_allclose(curve, CONFIDENCE_WEIGHTS, atol=1e-5)
    print(f"Verified v11 on {len(rows)} training pairs and {len(cal)} calibration windows.")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        train()
