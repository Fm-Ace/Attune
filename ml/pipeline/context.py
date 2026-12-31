"""Offline one-window context experiment. Run without --final to freeze a dev candidate."""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from ml.classifier import NAVIGATION
from ml.window_text import clean

from . import data
from .corpus import BINARY, corpus
from .features import ROOT, digest, version
from .routing import evaluate_gate, fit_gate, routed
from .training import margins

OUTPUT = ROOT / "context"


def previous(row):
    """Callers supply only an immediately preceding window within the same active task."""
    app = (row.get("prev_app") or "").strip()
    title = (row.get("prev_title") or "").strip()
    if not app or not title or NAVIGATION.fullmatch(title):
        return None
    return clean(dict(task=row["task"], app=app, title=title))


def words(title):
    return set(re.findall(r"\w+", title.casefold()))


def signals(row, prior):
    """Interact previous relevance with continuity and specificity of the current window."""
    def app(name):
        return name.casefold().removesuffix(".exe")

    current = words(row["title"])
    shared = current & words(previous(row)["title"])
    same = app(row["app"]) == app(row["prev_app"])
    return np.array([prior, prior * same, prior * len(shared) / max(1, len(current)),
                     prior * min(len(current), 6) / 6])


def review_features(row):
    title = words(row["title"])
    prior = previous(row)
    shared = title & words(prior["title"]) if prior else set()
    return [1, len(title), len(shared), len(title & words(row["task"]))]


def fit_review(rows):
    # The app alone cannot distinguish a useful conversation from an ambiguous one.
    rows = [r for r in rows if r["expected"] != "neutral"]
    x = [review_features(r) for r in rows]
    y = [r["expected"] == "review" for r in rows]
    model = LogisticRegression(class_weight="balanced").fit(np.array(x)[:, 1:], y)
    return [float(model.intercept_[0]), *model.coef_[0].tolist()]


def context_route(row, coefficients):
    if NAVIGATION.fullmatch(row["title"]):
        return "neutral"
    return "review" if np.dot(review_features(row), coefficients) >= 0 else "binary"


def fit(rows, scores):
    x, y, weights = [], [], []
    for row, (base, prior) in zip(rows, scores, strict=True):
        if row["expected"] in BINARY and prior is not None:
            x.append([base, *signals(row, prior)])
            y.append(row["expected"] == "useful")
            weights.append(row["weight"])
    model = LogisticRegression(fit_intercept=False).fit(x, y, sample_weight=weights)
    current, *history = model.coef_[0]
    if current <= 0:
        raise ValueError("Current window lost its positive coefficient")
    # Keep corrections in units of the bundled margin. These are not calibrated probabilities.
    return (np.array(history) / current).tolist()


def fuse(row, base, prior, coefficients):
    if prior is None or previous(row) is None or abs(base) >= 0.6:
        return base
    delta = signals(row, prior) @ coefficients
    return base + float(np.clip(delta, -0.6, 0.6))


def predict(row, coefficients, classifier):
    """Score one new row in memory using ml.classifier.load_classifier(). No disk cache."""
    from ml.classifier import USEFUL_CUTOFF

    def margin(window):
        vector = classifier.vector(window["task"], window["title"])
        return float(vector @ classifier.weights) - USEFUL_CUTOFF

    row = clean(row)
    prior = previous(row)
    return fuse(row, margin(row), margin(prior) if prior else None, coefficients)


def score(rows):
    """Batch scoring for synthetic rows only. Never infer history from row order."""
    priors = [previous(r) for r in rows]
    values = margins("clean", rows + [p for p in priors if p], {})
    old = iter(values[len(rows):])
    return [(float(base), float(next(old)) if p else None)
            for base, p in zip(values[:len(rows)], priors, strict=True)]


def shuffled_indices(rows):
    """Rotate previous windows within each goal, keeping apps paired with their titles."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["task"]].append(i)
    rng = random.Random(42)
    indices = list(range(len(rows)))
    for group in groups.values():
        rng.shuffle(group)
        for i, j in zip(group, group[1:] + group[:1], strict=True):
            indices[i] = j
    return indices


def summary(records, field):
    windows = defaultdict(list)
    by_task = defaultdict(list)
    binary = [r for r in records if r["expected"] in BINARY]
    for r in binary:
        key = r["app"].casefold().removesuffix(".exe"), r["title"].casefold()
        windows[key].append(r)
        by_task[key, r["task"]].append(r)

    def switches(groups):
        return [g for g in groups.values() if {r["expected"] for r in g} == BINARY]

    history = switches(by_task)
    dependent = [r for g in history for r in g]
    goals = [g for g in switches(windows) if len({r["task"] for r in g}) == len(g)]

    def right(r):
        return r["expected"] == r[field]

    return dict(binary=len(binary), correct=sum(map(right, binary)),
                false_alarms=sum(not right(r) and r["expected"] == "useful" for r in binary),
                misses=sum(not right(r) and r["expected"] == "distracting" for r in binary),
                dependent=len(dependent), dependent_correct=sum(map(right, dependent)),
                incidental=len(binary) - len(dependent),
                incidental_correct=sum(map(right, binary)) - sum(map(right, dependent)),
                history=len(history), history_correct=sum(all(map(right, g)) for g in history),
                switches=len(goals), switches_correct=sum(all(map(right, g)) for g in goals),
                fixed=sum(right(r) and r["base"] != r["expected"] for r in binary),
                broken=sum(not right(r) and r["base"] == r["expected"] for r in binary))


def save_rows(role, rows):
    with (OUTPUT / f"{role}.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(role, rows, coefficients, gates, review):
    scores = score(rows)
    records = []

    def tag(value):
        return "useful" if value >= 0 else "distracting"

    for i, j in enumerate(shuffled_indices(rows)):
        row = rows[i]
        base, prior = scores[i]
        changed = fuse(row, base, prior, coefficients)
        other = dict(row, prev_title=rows[j]["prev_title"], prev_app=rows[j]["prev_app"])
        control = fuse(other, base, scores[j][1], coefficients)
        records.append(dict(row, base_margin=base, prior_margin=prior, fused_margin=changed,
                            shuffled_index=j, base=tag(base), fused=tag(changed), shuffled=tag(control)))
    report = {name: summary(records, name) for name in ("base", "fused", "shuffled")}
    for name, gate in gates.items():
        routes = list(routed(gate, rows))
        report[name] = evaluate_gate(rows, routes)
        for r, route in zip(records, routes, strict=True):
            r[name] = route
    for r in records:
        r["context_gate"] = context_route(r, review)
        r["decision"] = r["fused"] if r["context_gate"] == "binary" else r["context_gate"]
    report["context_gate"] = evaluate_gate(records, (r["context_gate"] for r in records))
    report["end_to_end"] = dict(correct=sum(r["decision"] == r["expected"] for r in records),
                                total=len(records))
    save_rows(role, records)
    return report


def regression(rows, coefficients):
    records = []
    for r, (base, prior) in zip(rows, score(rows), strict=True):
        if fuse(r, base, prior, coefficients) != base:
            raise ValueError("No-history fallback changed the original margin")
        records.append(dict(r, base_margin=base, base="useful" if base >= 0 else "distracting"))
    save_rows("regression", records)
    return summary(records, "base")


def probes(gates, review):
    rows = [
        dict(task="plan a birthday dinner", app="Teams", title="Dinner reservation for Saturday"),
        dict(task="review the lease", app="WhatsApp", title="Rent increase clause - landlord"),
        dict(task="diagnose high CPU usage", app="Taskmgr.exe", title="Task Manager - CPU performance"),
        dict(task="enable night light", app="SystemSettings.exe", title="Display - Night light"),
    ]
    for row in rows:
        row["expected"] = "useful"
        row["context_gate"] = context_route(row, review)
    for name, gate in gates.items():
        for r, route in zip(rows, routed(gate, rows), strict=True):
            r[name] = route
    return rows


def main():
    from . import sequences

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    splits = sequences.load()
    train = [clean(r) for r in splits["train"]]
    original = data.load()["train"]
    path = OUTPUT / "frozen.json"
    files = [Path(__file__), Path(__file__).with_name("routing.py"),
             Path(__file__).with_name("training.py"), Path(__file__).parents[1] / "window_text.py"]
    frozen = dict(code={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                  combined=version("combined"), pair=version("pair"),
                  training=digest([train, original]), review=fit_review(train), coefficients=fit(train, score(train)))
    if args.final:
        if not path.exists() or frozen != json.loads(path.read_text()):
            parser.error("Run dev before --final and keep the frozen model unchanged")
    else:
        path.write_text(json.dumps(frozen, indent=2))
    role = "test" if args.final else "dev"
    gates = dict(original_gate=fit_gate(original), augmented_gate=fit_gate(original + train))
    rows = [clean(r) for r in splits[role]]
    report = evaluate(role, rows, frozen["coefficients"], gates, frozen["review"])
    report["gate_probes"] = probes(gates, frozen["review"])
    report["regression"] = regression(corpus(1)["regression"], frozen["coefficients"])
    report["dataset"] = digest(rows)
    report["split"] = role
    report["candidate"] = digest(frozen)
    (OUTPUT / f"{role}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
