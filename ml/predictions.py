"""Suggest a label after the tracker has saved a new activity."""

import logging
from math import exp
import sqlite3
from contextlib import closing
from queue import Queue  # Pass saved row IDs to the worker in recording order.
from threading import Event, Thread  # Signal failure without blocking the tracker.

from ml.classifier import HEAD, REVISION, load_classifier

logger = logging.getLogger(__name__)


# Fit by python -m ml.calibrate for the frozen activity-v1 classifier.
CONFIDENCE_WEIGHTS = (0.126585, 2.965023, 1.625219)


def model_confidence(margin):
    """Estimate correctness separately for useful and distracting predictions."""
    if margin is None:
        return None
    bias, distance, useful = CONFIDENCE_WEIGHTS
    logit = bias + distance * abs(margin) + (useful if margin >= 0 else 0)
    # Avoid implying precise odds or certainty from a small synthetic sample.
    return min(0.95, round(20 / (1 + exp(-logit))) / 20)


def confidence_text(value):
    """Keep rule-based and pre-upgrade predictions unrated."""
    return "unrated" if value is None else f"~{value:.0%} benchmark confidence"


def prepare(db):
    """Keep predictions separate so older activity logs still work."""
    db.execute("""
        CREATE TABLE IF NOT EXISTS activity_predictions (
            activity_id INTEGER PRIMARY KEY REFERENCES activity_log(id) ON DELETE CASCADE,
            label TEXT NOT NULL,
            similarity REAL NOT NULL,
            model_revision TEXT NOT NULL
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS activity_reviews (
            id INTEGER PRIMARY KEY,
            activity_id INTEGER NOT NULL REFERENCES activity_predictions(activity_id),
            label TEXT NOT NULL CHECK(label IN ('useful','neutral','distracting')),
            reviewed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS reviews_by_activity ON activity_reviews(activity_id, id)")

    db.execute("""
        CREATE TABLE IF NOT EXISTS prediction_details (
            activity_id INTEGER PRIMARY KEY REFERENCES activity_predictions(activity_id) ON DELETE CASCADE,
            margin REAL,
            model_confidence REAL,
            personal_label TEXT,
            matched_activity_id INTEGER
        )
    """)


def predict(db, row_id, classifier):
    """Return a suggestion only after its first successful insert."""
    # The current task may have changed while the model was loading.
    row = db.execute("""
        SELECT app, title, task_context FROM activity_log
        WHERE id = ? AND idle = 0 AND trim(task_context) <> '' AND trim(title) <> ''
    """, (row_id,)).fetchone()
    if not row:
        return

    app, title, task = row
    suggestion, score, margin = classifier(app, title, task)
    confidence = model_confidence(margin)
    with db:
        result = db.execute("""
            INSERT INTO activity_predictions (activity_id, label, similarity, model_revision)
            VALUES (?, ?, ?, ?) ON CONFLICT(activity_id) DO NOTHING
        """, (row_id, suggestion, score, f"{REVISION}/{HEAD.stem}"))
        if not result.rowcount:
            return

        # Only explicit decisions count. Never teach the tracker its own guesses.
        match = db.execute("""
            SELECT r.label, r.activity_id FROM activity_reviews r
            JOIN activity_log a ON a.id = r.activity_id
            WHERE a.app = ? AND a.title = ? AND a.task_context = ?
            ORDER BY r.id DESC LIMIT 1
        """, (app, title, task)).fetchone()
        personal, source = match or (None, None)
        db.execute("""
            INSERT INTO prediction_details
                (activity_id, margin, model_confidence, personal_label, matched_activity_id)
            VALUES (?, ?, ?, ?, ?)
        """, (row_id, margin, confidence, personal, source))

    model = f"{suggestion} ({confidence_text(confidence)})"
    if match:
        return f"{personal} (personal, from #{source}) | model: {model}"
    return model


class Predictions:
    """Keep model startup and inference off the window polling thread."""

    def __init__(self, path):
        self.path = path
        self.rows = Queue()
        self.stopped = Event()
        self.thread = Thread(target=self._run, name="Attune predictions")

    def start(self):
        """Load the model in the background while tracking starts."""
        self.thread.start()

    def submit(self, row_id):
        """Queue a saved activity unless the worker has already exited."""
        if not self.stopped.is_set():
            self.rows.put(row_id)

    def close(self):
        """Finish queued predictions before closing the worker's connection."""
        self.rows.put(None)
        self.thread.join()

    def _run(self):
        """Use a separate SQLite connection owned by this thread."""
        try:
            classifier = load_classifier()
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("PRAGMA foreign_keys = ON")
                prepare(db)
                print("Predictions ready. Use set_task.py to set or change your task.", flush=True)
                while (row_id := self.rows.get()) is not None:
                    try:
                        suggestion = predict(db, row_id, classifier)
                        if suggestion:
                            print(f"#{row_id} Prediction: {suggestion}", flush=True)
                    except sqlite3.Error:
                        logger.exception("Could not save an activity prediction.")
        except Exception:
            logger.exception("Predictions stopped. Activity tracking will continue.")
        finally:
            self.stopped.set()
