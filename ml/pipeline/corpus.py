"""Keep scenarios intact and balance app families without inventing app names."""
import random
from collections import defaultdict

from .data import load
from ml.window_text import clean

BINARY = {"useful", "distracting"}


def select(rows, limit):
    """Sample whole legacy groups. Always include the new contextual training examples."""
    groups = defaultdict(list)
    selected = []
    for row in rows:
        if row["expected"] in BINARY:
            if row["source"] == "contextual_train":
                selected.append(row)
            else:
                groups[row["group"]].append(row)
    keys = sorted(groups)
    random.Random(42).shuffle(keys)
    count = 0
    for group in keys:
        if limit and count >= limit:
            break
        selected.extend(groups[group])
        count += len(groups[group])
    return selected


def weights(rows):
    """Cap Chrome's contribution at half while retaining every selected example."""
    browser = [r["app"].lower().removesuffix(".exe") == "chrome" for r in rows]
    base = [r["weight"] * (0.1 if r["source"] == "diverse" else 1) for r in rows]
    total = sum(w for w, flag in zip(base, browser) if flag)
    scale = min(1, (sum(base) - total) / total) if 0 < total < sum(base) else 1
    return [w * scale if chrome else w for chrome, w in zip(browser, base)]


def corpus(limit, final=False, raw=False):
    splits = load()
    splits["train"] = select(splits["train"], limit)
    if not final:
        del splits["test"]
    for role, rows in splits.items():
        if not raw:
            splits[role] = [clean(r) for r in rows]
    # Normalization can expose overlaps that were hidden by different app suffixes
    if not raw:
        seen = {}
        for role, rows in splits.items():
            for r in rows:
                if r["expected"] == "neutral" and not r["source"].startswith("contextual_"):
                    continue
                key = r["title"].casefold()
                if seen.setdefault(key, role) != role:
                    raise ValueError(f"Normalized title crosses {role} and {seen[key]}")
    return splits
