"""Suggest a label after the tracker has saved a new activity."""

import logging
import sqlite3
from contextlib import closing
from queue import Queue
from threading import Event, Thread

from ml.classifier import HEAD, REVISION, load_classifier

logger = logging.getLogger(__name__)


def prepare(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS activity_predictions (
            activity_id INTEGER PRIMARY KEY REFERENCES activity_log(id) ON DELETE CASCADE,
            label TEXT NOT NULL,
            similarity REAL NOT NULL,
            model_revision TEXT NOT NULL
        )
    """)


def predict(db, row_id, classifier):
    # The current task may have changed while the model was loading.
    row = db.execute("""
        SELECT app, title, task_context FROM activity_log
        WHERE id = ? AND idle = 0 AND trim(task_context) <> '' AND trim(title) <> ''
    """, (row_id,)).fetchone()
    if not row:
        return

    app, title, task = row
    suggestion, score = classifier(app, title, task)
    with db:
        db.execute("""
            INSERT INTO activity_predictions (activity_id, label, similarity, model_revision)
            VALUES (?, ?, ?, ?) ON CONFLICT(activity_id) DO NOTHING
        """, (row_id, suggestion, score, f"{REVISION}/{HEAD.stem}"))


class Predictions:
    """Keep model startup and inference off the window polling thread."""

    def __init__(self, path):
        self.path = path
        self.rows = Queue()
        self.stopped = Event()
        self.thread = Thread(target=self._run, name="Attune predictions")

    def start(self):
        self.thread.start()

    def submit(self, row_id):
        if not self.stopped.is_set():
            self.rows.put(row_id)

    def close(self):
        self.rows.put(None)
        self.thread.join()

    def _run(self):
        try:
            classifier = load_classifier()
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("PRAGMA foreign_keys = ON")
                prepare(db)
                while (row_id := self.rows.get()) is not None:
                    try:
                        predict(db, row_id, classifier)
                    except sqlite3.Error:
                        logger.exception("Could not save an activity prediction.")
        except Exception:
            logger.exception("Predictions stopped. Activity tracking will continue.")
        finally:
            self.stopped.set()
