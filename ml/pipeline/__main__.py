"""Run repeatable public-data experiments with python -m ml.pipeline."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path
from hashlib import sha256

import joblib
import numpy as np

from . import data
from .corpus import corpus
from .features import ROOT, digest
from .metrics import metrics, predictions
from .routing import fit_gate, routed, evaluate_gate
from .training import CANDIDATES, fit, margins, calibrate


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf8")
    temp.replace(path)


def run(name, splits, target):
    started = time.perf_counter()
    model = fit(name, splits["train"])
    cal = splits["calibration"]
    calibration = calibrate(cal, margins(name, cal, model))
    if name == "clean":
        write_json(target / "confidence.json", [calibration.intercept_[0], *calibration.coef_[0]])
    # Keep fitted research artifacts away from live weights
    joblib.dump((model, calibration), target / "head.joblib")
    report = {}
    for role in ("dev", "regression", "test"):
        if role not in splits:
            continue
        rows = splits[role]
        scores = margins(name, rows, model)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid prediction")
        records = list(predictions(rows, scores, calibration))
        with (target / (role + ".csv")).open("w", encoding="utf8", newline="") as f:
            fields = ["group", "source", "task", "app", "title", "expected", "guess", "route", "margin", "confidence"]
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        report[role] = metrics(records)
        if name in ("raw", "clean"):
            from ml.confidence import model_confidence
            current = (calibration.intercept_[0], *calibration.coef_[0])
            live = [dict(r, confidence=model_confidence(r["margin"], current)) for r in records]
            report[role + "_rounded"] = metrics(live)
            original = [dict(r, confidence=model_confidence(r["margin"])) for r in records]
            report[role + "_old_confidence"] = metrics(original)
        if role == "regression":
            hard = [r for r in records if r["source"] == "blind13b"]
            report["blind13b"] = metrics(hard)
            if name in ("raw", "clean"):
                from ml.window_text import clean
                variants = [dict(r, title=r["title"] + " - Google Chrome") for r in hard]
                if name == "clean":
                    variants = [clean(r) for r in variants]
                changed = margins(name, variants, model)
                report["blind13b"]["suffix_flips"] = int(sum(
                    (r["margin"] >= 0) != (score >= 0) for r, score in zip(hard, changed)
                ))
                report["blind13b_rounded"] = metrics([r for r in live if r["source"] == "blind13b"])
                report["blind13b_old_confidence"] = metrics(
                    [r for r in original if r["source"] == "blind13b"]
                )
    report["elapsed_seconds"] = time.perf_counter() - started
    return report


def compare(folder):
    results = []
    for f in sorted(folder.glob("*/metrics.json")):
        result = json.loads(f.read_text())
        for role, item in result.items():
            if isinstance(item, dict):
                results.append(dict(model=f.parent.name, split=role, **item))
    if not results:
        raise ValueError("No completed runs")
    with (folder / "comparison.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]) + ["suffix_flips"])
        writer.writeheader()
        writer.writerows(results)
    print(folder / "comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "train", "benchmark", "compare", "report"])
    parser.add_argument("--models", nargs="+", choices=CANDIDATES, default=["overlap", "tfidf", "clean", "context"])
    parser.add_argument("--limit", type=int, default=0, help="Legacy training row target. 0 uses all groups")
    parser.add_argument("--final", action="store_true", help="Also reveal the held-out test results")
    parser.add_argument("--force", action="store_true", help="Recompute completed metrics")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("Use a nonnegative training limit")
    if args.action == "validate":
        print(json.dumps(data.validate(data.load()), indent=2))
        return

    import torch
    import transformers
    import sklearn
    import onnxruntime
    from .models import CHECKPOINTS
    from ml.classifier import HEAD, V13, encoder_files

    package = Path(__file__).parent
    files = list(package.glob("*.py")) + [HEAD, V13, *encoder_files(HEAD)]
    files += [package.parent / f for f in ("classifier.py", "confidence.py", "pair.py", "window_text.py")]
    files += sorted((ROOT / "onnx").glob("*.onnx"))
    splits = corpus(args.limit, args.final, raw=True)
    manifest = dict(limit=args.limit, seed=42, test=args.final, python=platform.python_version(),
                    torch=torch.__version__, transformers=transformers.__version__,
                    onnxruntime=onnxruntime.__version__, sklearn=sklearn.__version__, numpy=np.__version__, checkpoints=CHECKPOINTS,
                    hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                    dataset=digest(splits), rows={k:len(v) for k,v in splits.items()})
    folder = ROOT / "runs" / digest(manifest)[:16]
    folder.mkdir(exist_ok=True, parents=True)
    write_json(folder / "manifest.json", manifest)
    print(folder, flush=True)
    if args.action in ("report", "compare"):
        compare(folder)
        return
    cleaned = corpus(args.limit, args.final)
    gate_path = folder / "routing.json"
    if not gate_path.exists() or args.force:
        gate = fit_gate(data.load()["train"])
        write_json(gate_path, {role: evaluate_gate(rows, routed(gate, rows))
                               for role, rows in cleaned.items() if role != "train"})
        joblib.dump(gate, folder / "routing.joblib")
    failures = {}
    for name in dict.fromkeys(args.models):
        target = folder / name
        target.mkdir(exist_ok=True)
        path = target / "metrics.json"
        if path.exists() and not args.force:
            print(name, "already complete", flush=True)
            continue
        if path.exists():
            path.replace(target / "previous.json")
        print("Running", name, flush=True)
        try:
            scores = run(name, splits if name in ("raw", "v13") else cleaned, target)
            write_json(path, scores)
            print(name, scores["dev"]["correct"], scores["regression"]["correct"], flush=True)
        except Exception as exc:
            failures[name] = str(exc)[:300]
            print("Failed", name, failures[name], flush=True)
        finally:
            if name in ("float", "int8", "int8-bge", "int8-pair"):
                from .onnx_model import _load
                _load.cache_clear()
    if any(folder.glob("*/metrics.json")):
        compare(folder)
    if failures:
        raise SystemExit("Incomplete candidates: " + ", ".join(failures))


if __name__ == "__main__":
    main()
