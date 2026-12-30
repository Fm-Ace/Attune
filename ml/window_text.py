"""Normalize only the encoder input and preserve original titles for history and reviews."""
import re

SUFFIX = re.compile(
    r"\s+[-–—]\s+(Google Chrome|Mozilla Firefox|Microsoft Edge|Brave|Safari|"
    r"Microsoft Word|Microsoft PowerPoint|Microsoft Excel|Visual Studio Code)$", re.I
)


def clean(row):
    """Preserve site names and document extensions. Keep raw data unchanged."""
    title = " ".join(row["title"].split())
    title = SUFFIX.sub("", title).strip() or title
    task = " ".join(row["task"].split())
    return dict(row, title=title, task=task)


def window_vector(classifier, task, title):
    window = clean({"task": task, "title": title})
    return classifier.vector(window["task"], window["title"])
