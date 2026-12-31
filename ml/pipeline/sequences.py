"""Two consecutive foreground windows per example, from synthetic scenarios only."""

import csv
import hashlib
from collections import Counter

from ml.pipeline import data
from ml.window_text import clean

ROOT = data.ROOT / "sequences"
FIELDS = ["group", "task", "app", "title", "prev_app", "prev_title", "expected"]
TEST_SHA256 = "5dad0bbaa28e3a093ca1de30a71e8a7a24b62a2b10cca702ce88d4993bd16fe7"
# Only generic shell/browser navigation can recur, and only as a neutral current window.
NAVIGATION = {
    "new tab", "this pc", "about:blank", "quick access", "file explorer",
    "documents - file explorer", "desktop", "recycle bin", "downloads",
}


def _key(value):
    return " ".join(value.casefold().split())


def _title(value):
    return _key(clean({"title": value, "task": ""})["title"])


def validate(splits, historical):
    """Catch overlaps even when a previous title becomes a current title elsewhere."""
    if splits.keys() != {"train", "dev", "test"}:
        raise ValueError("Expected train, dev and test")
    owners = {}
    seen = set()

    def claim(field, key, role):
        prior = owners.setdefault((field, key), role)
        if prior != role:
            raise ValueError(f"Overlapping {field} in {prior} and {role}: {key}")

    for rows in historical.values():
        for row in rows:
            claim("task", _key(row["task"]), "historical")
            claim("group", _key(row["group"]), "historical")
            key = _title(row["title"])
            if key not in NAVIGATION or row["expected"] != "neutral":
                claim("title", key, "historical")

    summary = {}
    for role, rows in splits.items():
        if not rows:
            raise ValueError(f"Empty {role}")
        for row in rows:
            if None in row or not all((row.get(k) or "").strip() for k in FIELDS):
                raise ValueError(f"Missing fields in {role}")
            if row["expected"] not in {"useful", "distracting", "neutral", "review"}:
                raise ValueError(f"Unknown label in {role}")
            task = _key(row["task"])
            title, previous = _title(row["title"]), _title(row["prev_title"])
            pair = task, title, previous
            if pair in seen:
                raise ValueError(f"Duplicate or conflicting sequence in {role}")
            seen.add(pair)
            claim("task", task, role)
            claim("group", _key(row["group"]), role)
            claim("title", previous, role)
            if title not in NAVIGATION or row["expected"] != "neutral":
                claim("title", title, role)
        summary[role] = {
            "rows": len(rows),
            "groups": len({r["group"] for r in rows}),
            "labels": dict(Counter(r["expected"] for r in rows)),
        }
    return summary


def load():
    splits = {}
    for role in ("train", "dev", "test"):
        path = ROOT / f"{role}.csv"
        if role == "test":
            digest = hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
            if digest != TEST_SHA256:
                raise ValueError("Sealed sequence challenge changed")
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, strict=True)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Invalid columns in {role}")
            splits[role] = [dict(row, source="sequences", weight=1.0) for row in reader]
    validate(splits, data.load())
    return splits
