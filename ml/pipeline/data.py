"""Roles for the public research corpus. Never read local activity or review data."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "datasets"

# Historical names are misleading. V13 already fitted its final layer on its DEV set.
LEGACY = {
    "train": (
        "workflows", "holdout", "unseen", "verification", "calibration", "check",
        "contrast", "selection", "switches", "context", "contrasts_v7", "variety",
        "intent", "public", "practical", "diverse", "context13",
        "windows_test", "field_check", "audit", "contrasts13",
    ),
    "dev": (),
    "calibration": ("windows_fit",),
    "test": (),
    "regression": (
        "release", "sessions", "desktop", "fresh", "switchback", "nearby",
        "field10", "recheck", "check11", "blind12", "blind13", "blind13b",
    ),
}


def _legacy(source):
    if source == "contrasts13":
        from ml.research.final13 import contrasts

        # Five renderings of the same 4 goals x 4 titles per source line.
        for index, row in enumerate(contrasts()):
            yield dict(row, source=source, group=f"{source}/{index // 80}", weight=0.25)
        return

    with (ROOT / f"{source}.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file, strict=True):
            yield dict(row, source=source, group=f"{source}/{_key(row['task'])}", weight=1.0)


def load():
    challenge = (ROOT / "contextual/test.csv").read_text(encoding="utf8")
    checksum = hashlib.sha256(challenge.encode()).hexdigest()
    if checksum != "d7550ceb3677d9af96ea5365cd7d7201c440737d8881a698fd5ca780d4288aa2":
        raise ValueError("The sealed challenge changed. Review and version the replacement first.")
    splits = {}
    for role, sources in LEGACY.items():
        rows = [row for source in sources for row in _legacy(source)]
        if role != "regression":
            path = ROOT / "contextual" / f"{role}.csv"
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows.extend(
                    dict(row, source=f"contextual_{role}", weight=1.0)
                    for row in csv.DictReader(file, strict=True)
                )
        splits[role] = rows
    validate(splits)
    return splits


def _key(value):
    return " ".join(value.casefold().split())


def validate(splits):
    """Reject duplicate pairs and leaks before fitting. Only old neutral UI can recur."""
    if splits.keys() != LEGACY.keys():
        raise ValueError("Expected train, dev, calibration, test and regression")
    seen, pairs, summary = {}, set(), {}
    for role, rows in splits.items():
        if not rows:
            raise ValueError(f"Empty split {role}")
        for row in rows:
            if None in row or any(
                not row.get(k, "").strip() for k in ("task", "title", "app", "group", "source")
            ):
                raise ValueError(f"Invalid fields in {role}")
            if row.get("expected") not in ("useful", "distracting", "neutral", "review"):
                raise ValueError(f"Unknown label in {role}")
            legacy = row["source"] in LEGACY[role]
            if not legacy and (role == "regression" or row["source"] != f"contextual_{role}"):
                raise ValueError(f"Wrong source in {role}")
            pair = _key(row["task"]), _key(row["title"])
            if pair in pairs:
                raise ValueError(f"Duplicate or conflicting task/title in {role}")
            pairs.add(pair)
            for field in ("task", "title", "group"):
                key = field, _key(row[field])
                shared = field == "title" and legacy and row["expected"] == "neutral"
                prior, allowed = seen.get(key, (role, shared))
                if prior != role and not (allowed and shared):
                    raise ValueError(f"Overlapping {field} in {prior} and {role}")
                seen[key] = prior, shared and allowed
        summary[role] = {
            "rows": len(rows),
            "groups": len({row["group"] for row in rows}),
            "labels": dict(Counter(row["expected"] for row in rows)),
            "sources": dict(Counter(row["source"] for row in rows)),
        }
    return summary
