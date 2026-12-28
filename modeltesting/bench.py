"""Run one frozen encoder per process to isolate peak memory."""

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from ml.benchmark import evaluate
from ml.confidence import fit_confidence
from ml.experiment import read
from ml.fitting import ridge

ROOT = Path(__file__).parent


def examples(name):
    if name in ("blind", "fresh"):
        with (ROOT / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))
    return [r for r in read(name) if r["expected"] != "neutral"]


def encoder(kind, folder):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(1)
    pair = kind in ("pair", "nli")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = (
        (AutoModelForSequenceClassification if pair else AutoModel)
        .from_pretrained(folder, local_files_only=True, use_safetensors=True)
        .eval()
    )

    @torch.inference_mode()
    def batch(items):
        first, second = zip(*items, strict=True)
        tokens = tok(
            list(first),
            list(second) if pair else None,
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        out = model(**tokens, output_hidden_states=pair)
        if pair:
            logits = out.logits
            if kind == "nli":
                idx = next(i for i, v in model.config.id2label.items() if v.lower() == "entailment")
                logits = logits[:, idx : idx + 1] - torch.logsumexp(
                    torch.cat([logits[:, :idx], logits[:, idx + 1 :]], 1), 1, keepdim=True
                )
            # Preserve the pretrained score alongside a joint representation of both texts.
            hidden = out.hidden_states[-1][:, 0]
            return torch.cat([torch.nn.functional.normalize(hidden), logits[:, :1]], 1).numpy()
        # Exclude padding so other titles in the same batch cannot change the average.
        mask = tokens.attention_mask.unsqueeze(-1)
        h = out.last_hidden_state
        pooled = h[:, 0] if kind in ("cls", "query_cls") else (h * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(pooled).numpy()

    def vectors(rows, size=16):
        pairs = [(r["task"], r["title"]) for r in rows]
        if kind == "nli":
            pairs = [(b, "This activity helps me " + a + ".") for a, b in pairs]
        if kind == "query_cls":
            pairs = [
                ("Represent this sentence for searching relevant passages: " + a, b) for a, b in pairs
            ]
        if kind == "e5":
            pairs = [("query: " + a, "passage: " + b) for a, b in pairs]
        items = pairs if pair else [(s, None) for s in dict.fromkeys(t for p in pairs for t in p)]
        z = np.vstack([batch(items[i : i + size]) for i in range(0, len(items), size)])
        if pair:
            return z
        lookup = dict(zip((s for s, _ in items), z, strict=True))
        a, b = (np.stack([lookup[p[i]] for p in pairs]) for i in range(2))
        return np.column_stack([b, abs(a - b), 10 * a * b, (a * b).sum(1)])

    return vectors


def run(kind, name, final, fresh=False):
    folder = ROOT / "cache" / name
    if (folder / "ready").read_text() != json.loads((ROOT / "pins.json").read_text())[name][0]:
        raise ValueError(name)
    encode = encoder(kind, folder)
    fit = examples("windows_fit")
    test = examples("windows_test")
    if final:
        fit += examples("switches")
        test = examples("fresh" if fresh else "blind")
    cal = examples("selection")
    rows = fit + cal + test
    encode(rows[:1])
    elapsed = time.process_time()
    wall = time.perf_counter()
    for row in rows[:12]:
        encode([row])
    ms = (time.perf_counter() - wall) * 1000 / 12
    # Estimate steady CPU at one prediction per settled window (three seconds).
    cpu = (time.process_time() - elapsed) * 100 / 12 / 3 / os.cpu_count()
    x = encode(rows)
    y = np.array([r["expected"] == "useful" for r in rows])
    n = len(fit)
    k = n + len(cal)
    # Tune a raw relevance threshold only on training examples.
    raw = x[:, -1].copy()
    cuts = np.unique(raw[:n])
    cut = cuts[((raw[:n, None] >= cuts) == y[:n, None]).mean(0).argmax()]
    baseline = ((raw[k:] >= cut) == y[k:]).mean()
    # Standardize relevance using training statistics. Keep the hidden vectors normalized.
    x[:, -1] = (raw - raw[:n].mean()) / max(raw[:n].std(), 1e-6)
    x = np.column_stack([x, np.ones(len(x))])
    weights = ridge(x[:n], 2.0 * y[:n] - 1, 3)
    margins = x[n:k] @ weights
    coef = fit_confidence(margins, (margins >= 0) == y[n:k])
    # The shared evaluator subtracts Attune's 0.1 cutoff.
    weights[-1] += 0.1
    result = evaluate(test, x[k:], weights, coef)
    result.update(
        model=name,
        raw=float(baseline),
        ms=ms,
        cpu=cpu,
        mb=psutil.Process().memory_info().peak_wset / 1e6,
        n=n,
        test=len(test),
    )
    if fresh and final:
        # Keep the paired outcomes for comparison within each task.
        result["correct"] = ((x[k:] @ weights >= 0.1) == y[k:]).astype(int).tolist()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(sys.argv[1], sys.argv[2], "--final" in sys.argv, "--fresh" in sys.argv)
