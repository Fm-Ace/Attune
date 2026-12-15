"""Suggest a label after the tracker has saved a new activity."""

import logging
import random
import sqlite3
import time
from contextlib import closing
from math import exp
from queue import Empty, Queue  # Pass saved row IDs to the worker in recording order.
from threading import Event, Thread  # Signal failure without blocking the tracker.

from ml.classifier import HEAD, REVISION, SIMILARITY, load_classifier
from ml.scheduler import Scheduler
from training import prepare_training, state

logger = logging.getLogger(__name__)


# Fit by python -m ml.calibrate for the frozen activity-v1 classifier.
CONFIDENCE_WEIGHTS = (0.126585, 2.965023, 1.625219)


def model_confidence(margin, coefficients=CONFIDENCE_WEIGHTS):
    """Estimate correctness separately for useful and distracting predictions."""
    if margin is None:
        return None
    bias, distance, useful = coefficients
    logit = bias + distance * abs(margin) + (useful if margin >= 0 else 0)
    # Avoid implying precise odds or certainty from a small synthetic sample.
    return min(0.95, round(20 / (1 + exp(-logit))) / 20)


def confidence_text(value, local=False):
    """Keep rule-based and pre-upgrade predictions unrated."""
    source = "local" if local else "benchmark"
    return "unrated" if value is None else f"~{value:.0%} {source} confidence"


def prepare(db):
    """Keep predictions separate so older activity logs still work."""
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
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
    prepare_training(db)


def predict(db, row_id, classifier):
    """Return a suggestion only after its first successful insert."""
    # The current task may have changed while the model was loading.
    row = db.execute(
        """
        SELECT app, title, task_context FROM activity_log
        WHERE id = ? AND idle = 0 AND trim(task_context) <> '' AND trim(title) <> ''
    """,
        (row_id,),
    ).fetchone()
    if not row:
        return

    app, title, task = row
    draw = random.random()
    # Encode outside the write lock. Read model pointers only after the vector is ready.
    started = time.perf_counter()
    values = classifier.vector(task, title) if hasattr(classifier, "vector") else None
    if values is None:
        suggestion, score, margin = classifier(app, title, task)
        confidence = model_confidence(margin)
    with db:
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM activity_predictions WHERE activity_id=?", (row_id,)).fetchone():
            return
        settings = state(db)
        sampled = settings["enabled"] and draw < 0.1
        revision = f"{REVISION}/{HEAD.stem}"
        if values is not None:
            from ml.retraining import live

            suggestion, confidence, margin, run = live(
                db,
                settings,
                classifier.weights,
                values,
                app,
                title,
                row_id,
                sampled,
                (time.perf_counter() - started) * 1000,
            )
            score = float(values[SIMILARITY])
            if run:
                revision += f"/local-{run}"
        result = db.execute(
            """
            INSERT INTO activity_predictions (activity_id, label, similarity, model_revision)
            VALUES (?, ?, ?, ?) ON CONFLICT(activity_id) DO NOTHING
        """,
            (row_id, suggestion, score, revision),
        )
        if not result.rowcount:
            return

        # Only explicit decisions count. Never teach the tracker its own guesses.
        match = db.execute(
            """
            SELECT r.label, r.activity_id FROM activity_reviews r
            JOIN activity_log a ON a.id = r.activity_id
            WHERE a.app = ? AND a.title = ? AND a.task_context = ?
            ORDER BY r.id DESC LIMIT 1
        """,
            (app, title, task),
        ).fetchone()
        personal, source = match or (None, None)
        db.execute(
            """
            INSERT INTO prediction_details
                (activity_id, margin, model_confidence, personal_label, matched_activity_id)
            VALUES (?, ?, ?, ?, ?)
        """,
            (row_id, margin, confidence, personal, source),
        )

        if sampled:
            db.execute(
                "INSERT INTO review_samples VALUES (?,?,0.1,'pending',NULL)", (row_id, time.time())
            )
            return f"Blind sample. Type {row_id} u, {row_id} n, {row_id} d or {row_id} skip."

    model = f"{suggestion} ({confidence_text(confidence, '/local-' in revision)})"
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
                with db:
                    prepare(db)
                print("Predictions ready. Use set_task.py to set or change your task.", flush=True)
                scheduler = Scheduler(db, classifier)
                while True:
                    try:
                        row_id = self.rows.get(timeout=0.1 if scheduler.job else 2)
                    except Empty:
                        try:
                            scheduler.tick()
                        except sqlite3.Error:
                            logger.exception("Training database unavailable")
                            scheduler.stop_job()
                        continue
                    if row_id is None:
                        scheduler.stop_job()
                        break
                    try:
                        suggestion = predict(db, row_id, classifier)
                        if suggestion:
                            print(f"#{row_id} Prediction: {suggestion}", flush=True)
                    except Exception:
                        logger.exception("Could not save an activity prediction.")
                        scheduler.stop_job()
                        # A dropped prediction invalidates any ongoing silent comparison.
                        try:
                            with db:
                                db.execute("""UPDATE training_state SET trial=NULL,automatic=0,
                                    reason='Missed a prediction. Activation disabled.' WHERE enabled=1""")
                        except sqlite3.Error:
                            logger.exception("Could not update training status.")
        except Exception:
            logger.exception("Predictions stopped. Activity tracking will continue.")
        finally:
            self.stopped.set()
