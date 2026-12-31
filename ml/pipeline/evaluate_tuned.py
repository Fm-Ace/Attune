"""Compare saved encoder checkpoints against the shipped model without changing it."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .corpus import corpus
from .features import digest
from .finetune import binary, load_model, score
from .metrics import metrics, predictions
from .training import calibrate, margins


def shuffle_previous(rows):
    """Move prior windows between unrelated goals without using the answer."""
    rng = np.random.default_rng(42)
    shuffled = []
    for row in rows:
        other = rng.choice([r for r in rows if r["group"] != row["group"]])
        shuffled.append(dict(row, prev_app=other["prev_app"], prev_title=other["prev_title"]))
    return shuffled


def choose_mix(base, learned, rows):
    """Match score scales and pick one conservative blend on development data."""
    ratio = np.mean(abs(base)) / max(np.mean(abs(learned)), 1e-8)
    sign = np.array([1 if r["expected"] == "useful" else -1 for r in rows])
    def loss(alpha):
        mixed = (1 - alpha) * base + alpha * learned * ratio
        return float(np.logaddexp(0, -sign * mixed).mean())

    return min((0., .1, .2, .3, .4, .5), key=loss), float(ratio)


def without_previous(rows):
    """Retain the same app prefix for the ablation so only earlier content changes."""
    return [dict(r, title=f"{r['app']}: {r['title']}", prev_app="", prev_title="") for r in rows]


def adjust(base, prior_effect, scale):
    """Limit the change to uncertain decisions and never shift a missing history."""
    correction = np.clip(prior_effect * scale, -.5, .5)
    return np.where(abs(base) < .5, base + correction, base)


def evaluate(checkpoint, final=False):
    from .sequences import load

    torch.set_num_threads(5)
    checkpoint = Path(checkpoint)
    spec = json.loads((checkpoint / "training.json").read_text())
    splits = corpus(spec["limit"], final=final)
    seq = load()
    history = spec["history"]
    train = splits["train"] + (binary(seq["train"]) if history else [])
    dev = binary(seq["dev"] if history else splits["dev"])
    if digest(train) != spec["train"] or digest(dev) != spec["dev"]:
        raise ValueError("Training or development split changed since this checkpoint")
    model, tokenizer = load_model(spec["name"], checkpoint)
    if torch.cuda.is_available():
        model.cuda()
    sets = {"dev": dev, "calibration": binary(splits["calibration"]),
            "regression": binary(splits["regression"]), "sequence_dev": binary(seq["dev"])}
    if final:
        sets["previous_test"] = binary(splits["test"])
        sets["sequence_test"] = binary(seq["test"])
        if history:
            sets["shuffled"] = shuffle_previous(sets["sequence_test"])
            sets["no_history"] = [dict(r, prev_app="", prev_title="") for r in sets["sequence_test"]]

    def predict(rows):
        if history and rows and "prev_title" in rows[0] and not any(r["prev_title"] for r in rows):
            rows = without_previous(rows)
        return score(model, tokenizer, rows, history).astype(float)

    # Development alone chooses the blend. The test sets never affect model selection.
    base = margins("clean", dev, {})
    learned = predict(dev)
    alpha, scale = choose_mix(base, learned, dev)
    result = {"alpha": alpha, "scale": scale, "checkpoint": checkpoint.name,
              "datasets": {k: digest(v) for k, v in sets.items()}}
    print(checkpoint.name, "blend", alpha, flush=True)

    def candidates(rows):
        b = margins("clean", rows, {})
        m = predict(rows)
        values = {"baseline": b, "tuned": m, "blend": (1 - alpha) * b + alpha * scale * m}
        if history:
            effect = np.zeros_like(m)
            selected = [i for i, r in enumerate(rows) if r.get("prev_title")]
            if selected:
                current = score(model, tokenizer, without_previous([rows[i] for i in selected]), False)
                effect[selected] = m[selected] - current
            values["guarded"] = adjust(b, effect, scale)
        return values

    cal = sets.pop("calibration")
    # No sequential calibration set yet. Confidence is diagnostic on sequence data.
    curves = {k: calibrate(cal, s) for k, s in candidates(cal).items()}
    output = checkpoint / ("final" if final else "development")
    output.mkdir(exist_ok=True)
    with (output / "decisions.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "model", "group", "goal", "app", "title", "expected", "guess",
                         "margin", "confidence", "previous_app", "previous_title"])
        for split, rows in sets.items():
            result[split] = {}
            values = candidates(rows)
            for name, scores in values.items():
                records = list(predictions(rows, scores, curves[name]))
                result[split][name] = metrics(records)
                if split in ("sequence_test", "shuffled", "no_history"):
                    from .context import summary
                    comparison = [dict(r, base="useful" if base_score >= 0 else "distracting")
                                  for r, base_score in zip(records, values["baseline"], strict=True)]
                    result[split][name].update(summary(comparison, "guess"))
                if split == "regression":
                    result.setdefault("hard", {})[name] = metrics(
                        [r for r in records if r["source"] == "blind13b"])
                for r in records:
                    writer.writerow([split, name, r["group"], r["task"], r["app"], r["title"],
                                     r["expected"], r["guess"], r["margin"], r["confidence"],
                                     r.get("prev_app"), r.get("prev_title")])
            print(split, [v["correct"] for v in result[split].values()], flush=True)
    (output / "scores.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--final", action="store_true")
    args = cli.parse_args()
    evaluate(args.checkpoint, args.final)
