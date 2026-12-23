"""Reproduce the v12 MiniLM update offline. Only the training split gets gradients"""

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.classifier import BLOCK, MODEL, PAIR, REVISION, V9, V12, load_classifier, model_folder
from ml.confidence import V12_CONFIDENCE, fit_confidence
from ml.research.calibrate import examples
from ml.research.selection import DEV, V12_FIT, check_splits, datasets, read


def train():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = AutoModelForSequenceClassification.from_pretrained(
        PAIR, local_files_only=True, use_safetensors=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_folder(MODEL, REVISION), local_files_only=True)
    fit = [r for r in datasets(V12_FIT) if r["expected"] != "neutral"]
    check_splits([fit, read("windows_fit"), datasets(DEV)])
    # Keep padding fixed to reproduce dropout across runs and reject silent truncation.
    tokens = tokenizer(
        [r["task"] for r in fit],
        [r["title"] for r in fit],
        padding="max_length",
        max_length=47,
        return_tensors="pt",
    )
    last = model.bert.encoder.layer[-1]
    del model.bert.encoder.layer[-1]
    # The first five layers stay frozen. Compute them once instead of once per epoch.
    with torch.no_grad():
        hidden = torch.cat(
            [
                model.bert(**{k: v[i : i + 48] for k, v in tokens.items()}).last_hidden_state
                for i in range(0, len(fit), 48)
            ]
        )
    mask = (1.0 - tokens.attention_mask[:, None, None, :]) * -10000.0
    block = torch.nn.ModuleList([last, model.bert.pooler, model.classifier])
    optimizer = torch.optim.AdamW(block.parameters(), lr=1e-5)
    targets = torch.tensor([float(r["expected"] == "useful") for r in fit])
    block.train()
    for epoch in range(2):
        for ids in torch.randperm(len(fit)).split(48):
            output = last(hidden[ids], attention_mask=mask[ids])[0]
            logits = model.classifier(model.bert.pooler(output)).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets[ids])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0)
            optimizer.step()
        print(f"Completed epoch {epoch + 1} on {len(fit)} pairs")
    return block.state_dict()


def verify():
    torch.testing.assert_close(train(), load_file(BLOCK), atol=1e-5, rtol=1e-5)
    # The live pair feature is logit / 5. Center cosine at the original 0.55.
    weights = np.insert(np.load(V9, allow_pickle=False), -2, 0.35)
    weights[-2] -= 2
    weights[-1] += 2 * 0.55 + 0.14
    np.testing.assert_allclose(weights, np.load(V12, allow_pickle=False), atol=1e-8)
    classifier = load_classifier(head=V12)
    curve = fit_confidence(*examples(read("windows_fit"), classifier.vector, weights), penalty=0.8)
    np.testing.assert_allclose(curve, V12_CONFIDENCE, atol=1e-5)
    print("Verified v12 block, decision weights and confidence curve.")


if __name__ == "__main__":
    verify()
