"""Rebuild the offline context example with the installed v13 final model"""

import json
from pathlib import Path

from ml.classifier import load_classifier
from ml.confidence import model_confidence

TASKS = ["Learn Python web scraping", "Study chemical reactions", "Practice playing guitar"]
WINDOWS = [
    ("YouTube", "Python web scraping tutorial", 7),
    ("Chrome", "How to balance chemical equations", 6),
    ("File Explorer", "Save As", 1),
    ("YouTube", "Beginner guitar chords", 4),
    ("VS Code", "scraper.py", 3),
    ("Chrome", "Beautiful Soup documentation", 4),
]


def main():
    classify = load_classifier()
    rows = []
    for app, title, minutes in WINDOWS:
        predictions = []
        for task in TASKS:
            label, _, margin = classify(app, title, task)
            predictions.append(dict(label=label, confidence=model_confidence(margin)))
        rows.append(dict(app=app, title=title, minutes=minutes, predictions=predictions))
    output = Path(__file__).resolve().parents[1] / "app" / "ui" / "examples.json"
    output.write_text(json.dumps(dict(tasks=TASKS, rows=rows), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
