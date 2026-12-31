"""Fine-tune every encoder block on public goal and title pairs. Never change live weights."""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.classifier import HEAD, MODEL, REVISION, model_folder
from ml.pair import load_pair_model
from ml.window_text import clean
from .corpus import BINARY, corpus, weights
from .features import ROOT, digest
from .models import CHECKPOINTS, folder


def inputs(rows, history):
    """Only add a preceding window when one was available at prediction time."""
    titles = []
    for r in rows:
        title = r["title"]
        if history and r.get("prev_title"):
            title = f"{r['app']}: {title} [previous] {r['prev_app']}: {r['prev_title']}"
        titles.append(title)
    return [r["task"] for r in rows], titles


def batches(rows, size, seed):
    """Keep opposing labels for the same window in the same minibatch."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["app"].lower(), r["title"].lower()].append(i)
    rng = random.Random(seed)
    units = list(groups.values())
    rng.shuffle(units)
    batch = []
    for unit in units:
        rng.shuffle(unit)
        if batch and len(batch) + len(unit) > size:
            yield batch
            batch = []
        batch.extend(unit)
    if batch:
        yield batch


def objective(scores, rows, weight):
    target = scores.new_tensor([r["expected"] == "useful" for r in rows])
    loss = F.binary_cross_entropy_with_logits(scores, target, reduction="none")
    # Encourage opposite decisions when only the goal or earlier activity changes
    same = [[a["app"] == b["app"] and a["title"] == b["title"] for b in rows] for a in rows]
    valid = torch.as_tensor(same, device=scores.device) & (target[:, None] > target[None, :])
    pairs = F.softplus(scores[None, :] - scores[:, None])
    importance = torch.minimum(weight[:, None], weight[None, :]) * valid
    return (loss * weight).mean() + .25 * (pairs * importance).sum() / len(rows)


def load_model(name, checkpoint=None):
    if checkpoint:
        path = checkpoint
    elif name == "l6":
        path = model_folder(MODEL, REVISION)
    else:
        path = folder(name)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if name == "l6" and not checkpoint:
        return load_pair_model(HEAD), tokenizer
    options = dict(num_labels=1, local_files_only=True, use_safetensors=True)
    if name == "modern":
        options.update(reference_compile=False, attn_implementation="eager")
    model = AutoModelForSequenceClassification.from_pretrained(path, **options)
    return model, tokenizer


def forward(model, tokenizer, rows, history=False):
    tokens = tokenizer(*inputs(rows, history), padding=True, truncation=True, max_length=128,
                       return_tensors="pt", return_token_type_ids=model.config.model_type == "bert")
    return model(**tokens.to(model.device)).logits.flatten()


@torch.inference_mode()
def score(model, tokenizer, rows, history=False):
    model.eval()
    return np.concatenate([forward(model, tokenizer, rows[i:i + 32], history).cpu().numpy()
                           for i in range(0, len(rows), 32)])


def binary(rows):
    return [clean(r) for r in rows if r["expected"] in BINARY]


def train(name, epochs=2, limit=2048, history=False, seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(5)
    splits = corpus(limit)
    rows, dev = splits["train"], binary(splits["dev"])
    if history:
        from .sequences import load

        seq = load()
        rows += binary(seq["train"])
        dev = binary(seq["dev"])
    spec = dict(name=name, epochs=epochs, limit=limit, seed=seed, history=history,
                base=CHECKPOINTS.get(name, str(HEAD.name)), train=digest(rows), dev=digest(dev),
                recipe=digest(Path(__file__).read_text(encoding="utf8")), torch=torch.__version__)
    dest = ROOT / "finetuned" / (name + "-" + digest(spec)[:12])
    dest.mkdir(parents=True, exist_ok=True)
    print("Run", dest, flush=True)
    summary = dest / "training.json"
    if summary.is_file():
        return dest
    model, tokenizer = load_model(name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    blocks = model.base_model.layers if name == "modern" else model.base_model.encoder.layer
    probes = [next(block.parameters()) for block in blocks]
    start_values = [p.detach().clone() for p in probes]
    encoder = list(model.base_model.parameters())
    ids = {id(p) for p in encoder}
    head = [p for p in model.parameters() if id(p) not in ids]
    rate = 1e-5 if name == "l6" else 2e-5
    optimizer = torch.optim.AdamW([dict(params=encoder, lr=rate), dict(params=head, lr=1e-4)],
                                  weight_decay=.01, foreach=False)
    w = torch.tensor(weights(rows), dtype=torch.float32, device=device)
    if history:
        w *= torch.tensor([3 if r.get("prev_title") else 1 for r in rows], device=device)
    w /= w.mean()
    best = float("inf")
    log = []
    for epoch in range(epochs):
        start = time.monotonic()
        model.train()
        for step, indices in enumerate(batches(rows, 24, seed + epoch)):
            examples = [rows[i] for i in indices]
            optimizer.zero_grad(set_to_none=True)
            logits = forward(model, tokenizer, examples, history)
            loss = objective(logits, examples, w[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step % 40 == 0:
                print(name, epoch + 1, step, round(loss.item(), 4), flush=True)
        predictions = score(model, tokenizer, dev, history)
        target = np.array([r["expected"] == "useful" for r in dev])
        dev_loss = float(np.logaddexp(0, predictions * (1 - 2 * target.astype(int))).mean())
        deltas = [float((p.detach() - s).abs().max()) for p, s in zip(probes, start_values)]
        if min(deltas) <= 0 or not np.isfinite(dev_loss):
            raise RuntimeError("Encoder update or validation failed")
        result = dict(epoch=epoch + 1, dev_loss=dev_loss, dev_correct=int(((predictions >= 0) == target).sum()),
                      seconds=round(time.monotonic() - start, 2), max_change_per_block=deltas)
        log.append(result)
        print("Dev", result["dev_correct"], len(dev), dev_loss, result["seconds"], flush=True)
        if dev_loss < best:
            best = dev_loss
            model.save_pretrained(dest, safe_serialization=True)
            tokenizer.save_pretrained(dest)
    spec.update(device=str(device), train_rows=len(rows), dev_rows=len(dev), log=log,
                best_epoch=min(log, key=lambda x: x["dev_loss"])["epoch"])
    summary.write_text(json.dumps(spec, indent=2), encoding="utf8")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["l6", "l12", "modern"])
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.limit < 0:
        parser.error("Use positive epochs and a nonnegative limit")
    train(args.model, args.epochs, args.limit, args.history)
