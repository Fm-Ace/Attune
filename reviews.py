"""Local review API shared by the terminal and future UI."""

import sqlite3
from contextlib import closing
from pathlib import Path

from ml.predictions import prepare

LABELS = ("useful", "neutral", "distracting")


class Reviews:
    """Each call opens its own connection so UI and tracker threads can share this object."""

    def __init__(self, path):
        self.uri = Path(path).resolve().as_uri() + "?mode=rw"
        with closing(self._connect()) as db, db:
            prepare(db)
            db.execute("""
                CREATE TABLE IF NOT EXISTS activity_reviews (
                    id INTEGER PRIMARY KEY,
                    activity_id INTEGER NOT NULL REFERENCES activity_predictions(activity_id),
                    label TEXT NOT NULL CHECK(label IN ('useful','neutral','distracting')),
                    reviewed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS reviews_by_activity ON activity_reviews(activity_id, id)")

    def _connect(self):
        db = sqlite3.connect(self.uri, uri=True)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    # Keep the original prediction even after a user changes their mind.
    _SELECT = """
        SELECT a.id, a.app, a.title, a.task_context, p.model_revision,
               p.label AS prediction, r.label AS review, r.reviewed_at,
               COALESCE(r.label, p.label) AS label
        FROM activity_predictions p JOIN activity_log a ON a.id = p.activity_id
        LEFT JOIN activity_reviews r ON r.id = (
            SELECT MAX(id) FROM activity_reviews WHERE activity_id = p.activity_id
        )
    """

    def recent(self, limit=10):
        """Return the newest predicted activities as plain dictionaries."""
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute(self._SELECT + " ORDER BY p.activity_id DESC LIMIT ?", (limit,))]

    def _get(self, db, activity_id):
        if type(activity_id) is not int or not 0 < activity_id < 2**63:
            raise ValueError("Use a positive activity ID.")
        row = db.execute(self._SELECT + " WHERE p.activity_id = ?", (activity_id,)).fetchone()
        if row is None:
            raise ValueError(f"No saved prediction for #{activity_id}. Type recent to see available IDs.")
        return dict(row)

    def get(self, activity_id):
        """Show the task and window recorded at the time of the prediction."""
        with closing(self._connect()) as db:
            return self._get(db, activity_id)

    def save(self, activity_id, label):
        """Set a label, or pass 'confirm' to accept the original suggestion."""
        if label not in (*LABELS, "confirm"):
            raise ValueError("Choose useful, neutral, distracting or confirm.")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._get(db, activity_id)
            if label == "confirm":
                label = row["prediction"]
            if row["review"] != label:
                db.execute("INSERT INTO activity_reviews (activity_id, label) VALUES (?, ?)",
                           (activity_id, label))
            return self._get(db, activity_id)

    def undo(self, activity_id):
        """Remove only the latest decision for this activity."""
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._get(db, activity_id)["review"] is None:
                raise ValueError(f"#{activity_id} has no review to undo.")
            db.execute("DELETE FROM activity_reviews WHERE id = "
                       "(SELECT MAX(id) FROM activity_reviews WHERE activity_id = ?)", (activity_id,))
            return self._get(db, activity_id)
