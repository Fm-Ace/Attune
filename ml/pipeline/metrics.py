"""Measure useful versus distracting decisions, neutral routing and uncertainty separately."""
from collections import defaultdict

import numpy as np

from ml.classifier import NAVIGATION
from .corpus import BINARY


def predictions(rows, scores, calibration):
    x = np.column_stack([abs(scores), scores >= 0])
    confidence = calibration.predict_proba(x)[:, 1]
    for row, margin, chance in zip(rows, scores, confidence, strict=True):
        tag = "useful" if margin >= 0 else "distracting"
        # Compare the same navigation-only gate for all candidates including text baselines
        route = "neutral" if NAVIGATION.fullmatch(row["title"].strip()) else tag
        yield dict(row, guess=tag, route=route, margin=float(margin), confidence=float(chance))


def metrics(records):
    rows = [r for r in records if r["expected"] in BINARY]
    if not rows:
        raise ValueError("No binary examples in evaluation")
    groups = defaultdict(list)
    for r in rows:
        groups[r["app"].casefold().removesuffix(".exe"), r["title"].casefold()].append(r)
    switches = [g for g in groups.values() if {r["expected"] for r in g} == BINARY]
    correct = np.array([r["expected"] == r["guess"] for r in rows])
    trust = np.array([r["confidence"] for r in rows])
    accepted = trust >= .8
    neutral = [r for r in records if r["expected"] == "neutral"]
    review = [r for r in records if r["expected"] == "review"]
    return {
        "correct": int(correct.sum()), "binary": len(rows),
        "false_alarms": sum(r["expected"] == "useful" and r["guess"] == "distracting" for r in rows),
        "misses": sum(r["expected"] == "distracting" and r["guess"] == "useful" for r in rows),
        "switches_correct": sum(all(r["expected"] == r["guess"] for r in g) for g in switches),
        "switches": len(switches),
        "brier": float(np.mean((trust - correct) ** 2)),
        "mean_confidence": float(trust.mean()),
        "accepted_80": int(accepted.sum()), "correct_80": int(correct[accepted].sum()),
        "wrong_90": int(((trust >= .9) & ~correct).sum()),
        "navigation_hits": sum(r["route"] == "neutral" for r in neutral),
        "navigation_false": sum(r["route"] == "neutral" for r in rows),
        "neutral": len(neutral),
        "review_below_80": sum(r["confidence"] < .8 for r in review), "review": len(review),
    }
