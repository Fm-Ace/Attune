"""Review predictions while Attune runs or after it stops."""

import sqlite3
import sys
from pathlib import Path
from threading import Thread

from ml.predictions import confidence_text
from reviews import LABELS, Reviews

HELP = """Type a command and press Enter. Replace 42 with the activity ID.
  list        Show the latest predictions     42       Inspect the task and window
  42 u        Useful                          42 n     Neutral
  42 d        Distracting                     42 ok    Accept the suggestion
  42 undo     Undo the last review            42 skip  Reveal a blind sample
  samples     Show questions to answer        status   See learning progress
  train on    Start collecting reviews        help     Explain every command
Reviews apply to future matches of the same app, title and task."""


def describe(row):
    """Show the effective label first and keep the original visible."""
    if row["pending"]:
        if row.get("sample_id", row["id"]) != row["id"]:
            return f"#{row['id']} Blind review pending. Answer #{row['sample_id']} first."
        return f"#{row['id']} [{row['app']}] {row['title']} | {row['task_context']} | u/n/d/skip"
    status = confidence_text(row["model_confidence"], "/local-" in row["model_revision"])
    if row["source"] != "model":
        status = f"model: {row['prediction']}, {status}"
        if row["matched_activity_id"]:
            status = f"personal: {row['suggestion']} from #{row['matched_activity_id']}, {status}"
        if row["review"]:
            status = f"reviewed, {status}"
    return f"#{row['id']} {row['label']} ({status}) [{row['app']}] {row['title']}"


TRAINING_HELP = """Learning commands
  train on    Collect occasional blind reviews and check for improvements weekly.
  train off   Stop learning and switch back to the bundled model.
  status      Show the current model, feedback counts and last comparison.
  train       Request an evaluation when plugged in and idle for five minutes.
  auto on     Allow a model to go live after all checks and a seven-day trial.
  auto off    Keep the current model and block future switches.
  cancel      Cancel a queued check, evaluation or trial.
  rollback    Restore the previous model and disable automatic switching.
  training forget   Remove learned models but keep your reviews.
  training clear    Show how to delete reviews and learned models.
Blind samples need u, n, d or skip. Benchmark scores use synthetic examples.
Local scores use your reviewed windows. Neither score is a guarantee."""

# Keep the original commands for existing scripts. Destructive actions stay explicit.
SHORTCUTS = {
    "status": "status",
    "train": "evaluate",
    "train on": "on",
    "train off": "off",
    "auto on": "auto on",
    "auto off": "auto off",
    "cancel": "cancel",
    "rollback": "rollback",
}


def training_command(service, action):
    if action == "help":
        return TRAINING_HELP
    actions = {
        "": service.status,
        "status": service.status,
        "on": lambda: service.configure(enabled=True),
        "off": lambda: service.configure(enabled=False),
        "auto on": lambda: service.configure(automatic=True),
        "auto off": lambda: service.configure(automatic=False),
        "evaluate": service.request_run,
        "cancel": service.cancel,
        "rollback": service.rollback,
        "forget": service.forget_model,
        "clear": service.clear_reviews,
        "clear confirm": lambda: service.clear_reviews(confirm=True),
    }
    if action not in actions:
        raise ValueError(TRAINING_HELP)
    return format_status(actions[action]())


def format_status(data):
    """Show progress using the same snapshot a UI can get from TrainingService.status()."""
    counts = data["samples"]
    active = data["active"] or "bundled"
    enabled = "on" if data["enabled"] else "off"
    automatic = "on" if data["automatic"] else "off"
    lines = [
        f"Training {enabled} | Auto activation {automatic} | Model {active}",
        f"{data['reviewed']} reviewed ({data['minimum_reviews']} minimum) | "
        f"{counts.get('pending', 0)} waiting | {counts.get('skipped', 0)} skipped",
    ]
    validation = data["validation"]
    if validation["answers"]:
        lines.append(
            f"Blind checks: {validation['correct']}/{validation['answers']} correct "
            f"across {validation['days']} activity days."
        )
    else:
        lines.append("No blind answers for this model yet.")
    if data["trial"]:
        lines.append(f"Trial answers: {data['trial_answers']}/{data['minimum_trial_answers']}")
    comparison = data["comparison"]
    if comparison:
        lines.append(
            f"Last comparison (F1): candidate {comparison['candidate']['f1']:.1%}, "
            f"active {comparison['active']['f1']:.1%}."
        )
    lines.append(data["reason"])
    return "\n".join(lines)


def command(reviews, line):
    """Translate keyboard shortcuts into review API calls."""
    parts = line.lower().split()
    if parts in (["help"], ["?"]):
        return HELP + "\n\n" + TRAINING_HELP
    text = " ".join(parts)
    if text in SHORTCUTS:
        return training_command(reviews.training, SHORTCUTS[text])
    if parts[:1] == ["training"]:
        return training_command(reviews.training, " ".join(parts[1:]))
    if parts == ["samples"]:
        rows = reviews.training.pending()
        return "\n".join(describe(dict(row, pending=True)) for row in rows) or "No pending samples."
    if parts in (["list"], ["recent"]):
        return "\n".join(map(describe, reviews.recent())) or "No saved predictions yet."
    if not parts or len(parts) > 2:
        raise ValueError(HELP)
    number = parts[0].removeprefix("#")
    if not number.isdecimal() or len(number) > 19:
        raise ValueError(HELP)
    activity_id = int(number)
    if not 0 < activity_id < 2**63:
        raise ValueError("Use a positive activity ID.")
    if len(parts) == 1:
        row = reviews.get(activity_id)
        if row["pending"] and row["sample_id"] == activity_id:
            return describe(row)
        return f"{describe(row)}\nTask: {row['task_context']}"
    action = parts[1]
    if action == "skip":
        reviews.training.skip(activity_id)
        return describe(reviews.get(activity_id))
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
