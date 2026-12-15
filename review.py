"""Review predictions while Attune runs or after it stops."""

import sqlite3
import sys
from pathlib import Path
from threading import Thread

from ml.predictions import confidence_text
from reviews import LABELS, Reviews

HELP = """Type a command and press Enter. Replace 42 with an activity ID.
  recent    List predictions       42       Show the task and window
  42 u      Useful                 42 n     Neutral
  42 d      Distracting            42 ok    Confirm the suggestion
  42 undo   Undo the last review   help     Show commands
Reviews apply to future matches of the same app, title and task.
Percentages estimate model accuracy on synthetic examples only."""


def describe(row):
    """Show the effective label first and keep the original visible."""
    status = confidence_text(row["model_confidence"])
    if row["source"] != "model":
        status = f"model: {row['prediction']}, {status}"
        if row["matched_activity_id"]:
            status = f"personal: {row['suggestion']} from #{row['matched_activity_id']}, {status}"
        if row["review"]:
            status = f"reviewed, {status}"
    return f"#{row['id']} {row['label']} ({status}) [{row['app']}] {row['title']}"


def command(reviews, line):
    """Translate keyboard shortcuts into review API calls."""
    parts = line.lower().split()
    if parts in (["help"], ["?"]):
        return HELP
    if parts == ["recent"]:
        return "\n".join(map(describe, reviews.recent())) or "No saved predictions yet."
    if not parts or len(parts) > 2:
        raise ValueError(HELP)
    number = parts[0].removeprefix("#")
    if not number.isdecimal() or len(number) > 19:
        raise ValueError(HELP)
    activity_id = int(number)
    if len(parts) == 1:
        row = reviews.get(activity_id)
        return f"{describe(row)}\nTask: {row['task_context']}"
    action = parts[1]
    if action == "undo":
        return describe(reviews.undo(activity_id))
    shortcuts = {label[0]: label for label in LABELS}
    shortcuts["ok"] = "confirm"
    return describe(reviews.save(activity_id, shortcuts.get(action, action)))


def run(reviews, line):
    """Keep the terminal usable after a typo or a busy database."""
    try:
        print(command(reviews, line), flush=True)
    except (ValueError, sqlite3.Error) as error:
        print(f"Review failed: {error}", flush=True)
        return 1
    return 0


def start_terminal(path):
    """Wait for keyboard input separately so window polling never waits for Enter."""
    reviews = Reviews(path)

    def listen():
        for line in sys.stdin:
            if line.strip():
                run(reviews, line)

    print(HELP)
    Thread(target=listen, name="Attune review terminal", daemon=True).start()


if __name__ == "__main__":
    try:
        store = Reviews(Path(__file__).with_name("attune.db"))
    except sqlite3.Error as error:
        sys.exit(f"Start Attune first. Could not open the review database: {error}")
    sys.exit(run(store, " ".join(sys.argv[1:]) or "recent"))
