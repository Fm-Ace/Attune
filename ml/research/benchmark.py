"""Compare personal training recipes on fixed public examples. Never opens attune.db"""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from ml.classifier import (
    HEAD,
    MODEL,
    REVISION,
    USEFUL_CUTOFF,
    V5,
    V7,
    V8,
    V9,
    V10,
    V11,
    V12,
    V13,
    decision,
    encoder_files,
    load_classifier,
)
from ml.confidence import (
    CONFIDENCE_WEIGHTS,
    V3_CONFIDENCE,
    V5_CONFIDENCE,
    V7_CONFIDENCE,
    V8_CONFIDENCE,
    V9_CONFIDENCE,
    V10_CONFIDENCE,
    V11_CONFIDENCE,
    V12_CONFIDENCE,
    V13_CONFIDENCE,
    fit_confidence,
    model_confidence,
)
from ml.evaluation import metrics
from ml.fitting import adjust, calibrate_local
from ml.policy import CALIBRATION_ROWS, FIT_ROWS
from ml.research.experiment import read

ML_DIR = Path(__file__).resolve().parents[1]
CACHE = ML_DIR / "data" / "benchmark"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def matrices(names, refresh=False, *, tuned=True, head=None):
    """Cache only bundled CSV features. A model, feature or input change invalidates them."""
    encoder = None
    CACHE.mkdir(parents=True, exist_ok=True)
    code = (ML_DIR / "classifier.py").read_bytes()
    if tuned:
        # A retrained layer can change embeddings without changing its filename.
        head = head or HEAD
        code += (ML_DIR / "pair.py").read_bytes()
        for path in encoder_files(head):
            with path.open("rb") as layer:
                code += hashlib.file_digest(layer, "sha256").digest()
    for name in names:
        rows = read(name)
        # Reuse cached vectors only when both the model code and examples match
        key = digest(code + json.dumps(rows, sort_keys=True).encode())
        path = CACHE / f"{name}-{key}.npy"
        if refresh or not path.exists():
            if encoder is None:
                encoder = load_classifier(tuned=tuned, head=head)
            x = np.stack([encoder.vector(r["task"], r["title"]) for r in rows])
            np.save(path, x, allow_pickle=False)
        else:
            x = np.load(path, allow_pickle=False)
        if len(x) != len(rows) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {name} features. Retry with --refresh.")
        yield rows, x, key


def scored(rows, x, head):
    """Exclude navigation rules from binary calibration and probability comparisons."""
    keep = [
        i
        for i, row in enumerate(rows)
        if row["expected"] != "neutral" and decision(row["app"], row["title"], x[i], head)[1] is not None
    ]
    return [rows[i] for i in keep], x[keep]


def sample(rows, seed, budget, calibration):
    """Hold out entire tasks for calibration. Drop their titles from the fitting pool."""
    rng = np.random.default_rng(seed)
    tasks = rng.permutation(sorted({r["task"] for r in rows}))
    reserved = set()
    candidates = []
    for task in tasks:
        reserved.add(task)
        candidates.extend(i for i, r in enumerate(rows) if r["task"] == task)
        if len(candidates) >= calibration:
            break
    cal = rng.permutation(candidates)[:calibration]
    titles = {rows[i]["title"] for i in cal}
    available = [i for i, r in enumerate(rows) if r["task"] not in reserved and r["title"] not in titles]
    if len(available) < budget or len(cal) < calibration:
        raise ValueError("Not enough disjoint examples for these budgets.")
    return rng.permutation(available)[:budget], cal


def evaluate(rows, x, head, coef):
    margin = x @ head - USEFUL_CUTOFF
    guesses = [("useful" if m >= 0 else "distracting", model_confidence(m, coef)) for m in margin]
    result = metrics([SimpleNamespace(label=r["expected"]) for r in rows], guesses)
    result["accuracy"] = float(np.trace(result.pop("matrix")) / len(rows))
    return result


def compare(train, test, head, budget, calibration, seeds, penalty=None):
    """Pair each candidate with the old recipe on identical examples and report spread."""
    rows, x = train
    truth = np.array([r["expected"] == "useful" for r in rows])
    results = {"legacy": [], "anchored": []}
    for seed in range(seeds):
        fit, cal = sample(rows, seed, budget, calibration)
        for name, fitter, strength in [
            ("legacy", fit_confidence, 10),
            ("anchored", calibrate_local, penalty),
        ]:
            candidate = adjust(head, x[fit], truth[fit], penalty=strength)
            margins = x[cal] @ candidate - USEFUL_CUTOFF
            coef = fitter(margins, (margins >= 0) == truth[cal])
            results[name].append(evaluate(*test, candidate, coef))
    return {
        name: {
            metric: {
                "mean": float(np.mean([r[metric] for r in runs])),
                "sd": float(np.std([r[metric] for r in runs])),
            }
            for metric in runs[0]
        }
        for name, runs in results.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=HEAD, help="Compatible BGE activity head (.npy)")
    parser.add_argument("--budget", type=int, nargs="+", default=[FIT_ROWS, 48, 96])
    parser.add_argument("--calibration", type=int, default=CALIBRATION_ROWS)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--penalty", type=float, help="Override the adaptive ridge penalty")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--summary", action="store_true", help="Print a short table instead of JSON")
    args = parser.parse_args()
    if min(args.seeds, args.calibration, *args.budget) < 1:
        parser.error("Budgets and seed count must be positive.")
    head = np.load(args.head, allow_pickle=False)
    # Heads produced by ml.research.experiment use the unmodified encoder.
    path = args.head.resolve()
    curves = {
        V13.resolve(): V13_CONFIDENCE,
        HEAD.resolve(): CONFIDENCE_WEIGHTS,
        V5.resolve(): V5_CONFIDENCE,
        V7.resolve(): V7_CONFIDENCE,
        V8.resolve(): V8_CONFIDENCE,
        V9.resolve(): V9_CONFIDENCE,
        V10.resolve(): V10_CONFIDENCE,
        V11.resolve(): V11_CONFIDENCE,
        V12.resolve(): V12_CONFIDENCE,
    }
    curve = curves.get(path, V3_CONFIDENCE)
    train, test, audit = matrices(
        ["windows_fit", "windows_test", "audit"], args.refresh, tuned=path in curves, head=path
    )
    if head.shape != (train[1].shape[1],) or not np.isfinite(head).all():
        parser.error("Incompatible classifier head.")
    for key in ("task", "title"):
        if {r[key] for r in train[0]} & {r[key] for r in test[0]}:
            raise ValueError(f"Overlapping {key} in fit and test sets.")
    train_rows = scored(*train[:2], head)
    test_rows = scored(*test[:2], head)
    report = dict(
        model=MODEL,
        revision=REVISION,
        head=digest(args.head.read_bytes()),
        inputs=[group[2] for group in (train, test, audit)],
        python=platform.python_version(),
        numpy=np.__version__,
        seeds=args.seeds,
        calibration=args.calibration,
        penalty=args.penalty,
        test_count=len(test_rows[0]),
        baseline=evaluate(*test_rows, head, curve),
        audit=evaluate(*scored(*audit[:2], head), head, curve),
    )
    report["comparisons"] = {
        n: compare(train_rows, test_rows, head, n, args.calibration, args.seeds, args.penalty)
        for n in args.budget
    }
    if not args.summary:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(f"{report['test_count']} synthetic windows, {args.seeds} runs per training budget.")
    print("Fit labels     Accuracy    Calibration error (lower is better)")
    baseline = report["baseline"]
    print(f"Unadjusted     {baseline['accuracy']:>7.2%}    {baseline['ece']:>7.2%}")
    for n, recipes in report["comparisons"].items():
        current = recipes["anchored"]
        print(f"{n:<15}{current['accuracy']['mean']:>7.2%}    {current['ece']['mean']:>7.2%}")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
