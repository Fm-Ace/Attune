"""Local training controls. The terminal and UI never need to import Torch."""

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from ml.policy import MIN_CHANGES, MIN_REVIEWS, TRIAL_ROWS, model_revision
from ml.schema import prepare

WEEK = 7 * 86400


def pending_sample(db, app, title, task):
    """A repeated window must not reveal the answer to a pending question."""
    row = db.execute(
        """
        SELECT s.activity_id FROM review_samples s JOIN activity_log a ON a.id=s.activity_id
        WHERE s.status='pending' AND a.app=? AND a.title=? AND a.task_context=?
        ORDER BY s.activity_id LIMIT 1
    """,
        (app, title, task),
    ).fetchone()
    return row[0] if row else None


def state(db):
    cursor = db.execute("SELECT * FROM training_state WHERE id=1")
    return dict(zip((col[0] for col in cursor.description), cursor.fetchone(), strict=True))


def rollback(db, reason):
    """Switch predictors between rows. Never rewrite earlier predictions."""
    db.execute(
        """UPDATE training_state SET active=previous, previous=NULL, trial=NULL,
        automatic=0, requested=0, reason=?, next_check=?""",
        (reason, time.time() + WEEK),
    )
    db.execute("DELETE FROM training_trials")


class TrainingService:
    """Open a short-lived connection per request, safe to call from UI workers."""

    def __init__(self, path):
        self.uri = Path(path).resolve().as_uri() + "?mode=rw"
        with closing(self._connect()) as db, db:
            prepare(db)

    def _connect(self):
        db = sqlite3.connect(self.uri, uri=True)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def status(self):
        """Read a single snapshot so review totals and model IDs agree during a switch."""
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            result = state(db)
            # Compare the prediction recorded before the answer, never the corrected label.
            total, correct, days = db.execute(
                """
                SELECT count(*), coalesce(sum(p.label=r.label), 0),
                       count(DISTINCT date(a.start_time, 'unixepoch'))
                FROM review_samples s JOIN activity_reviews r ON r.id=s.answer
                JOIN activity_predictions p ON p.activity_id=s.activity_id
                JOIN activity_log a ON a.id=s.activity_id
                WHERE s.status='answered' AND p.model_revision=?
            """,
                (model_revision(result["active"]),),
            ).fetchone()
            result["validation"] = {"answers": total, "correct": correct, "days": days}
            result["minimum_reviews"] = MIN_REVIEWS
            result["minimum_trial_answers"] = TRIAL_ROWS
            result["samples"] = dict(
                db.execute("SELECT status,count(*) FROM review_samples GROUP BY status")
            )
            invited = sum(result["samples"].values())
            result["response_rate"] = result["samples"].get("answered", 0) / invited if invited else None
            result["class_counts"] = dict(
                db.execute("""SELECT label,count(*) FROM activity_reviews r
                WHERE id=(SELECT max(id) FROM activity_reviews WHERE activity_id=r.activity_id)
                GROUP BY label""")
            )
            result["reviewed"] = sum(result["class_counts"].values())
            result["trial_answers"] = db.execute(
                """SELECT count(*) FROM training_trials t
                JOIN review_samples s USING(activity_id)
                WHERE t.consumed=0 AND s.status='answered' AND t.candidate_conf IS NOT NULL
                AND t.run=coalesce(?,?)""",
                (result["trial"], result["active"]),
            ).fetchone()[0]
            latest = db.execute("SELECT metrics FROM training_runs ORDER BY id DESC LIMIT 1").fetchone()
            result["changes"] = result["generation"] - result["last_generation"]
            result["comparison"] = json.loads(latest[0]) if latest else None
            return result

    def pending(self, limit=10):
        """Only expose the task and window before a random review is answered."""
        with closing(self._connect()) as db:
            db.row_factory = sqlite3.Row
            return [
                dict(r)
                for r in db.execute(
                    """SELECT a.id,a.app,a.title,a.task_context
                FROM review_samples s JOIN activity_log a ON a.id=s.activity_id
                WHERE s.status='pending' ORDER BY a.id LIMIT ?""",
                    (limit,),
                )
            ]

    def skip(self, activity_id):
        with closing(self._connect()) as db, db:
            if not db.execute(
                """UPDATE review_samples SET status='skipped'
                WHERE activity_id=? AND status='pending'""",
                (activity_id,),
            ).rowcount:
                raise ValueError("That activity has no pending sample.")
        return self.status()

    def configure(self, *, enabled=None, automatic=None):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if enabled is False:
                db.execute("""UPDATE training_state SET enabled=0,automatic=0,active=NULL,
                    previous=NULL,trial=NULL,requested=0,reason='Training is off'""")
                db.execute("UPDATE review_samples SET status='skipped' WHERE status='pending'")
                db.execute("DELETE FROM training_trials")
            if enabled is True:
                db.execute("""UPDATE training_state SET enabled=1, next_check=0,
                    reason='Collecting reviews. Type samples to answer.' WHERE enabled=0""")
            if automatic is not None:
                if automatic and not state(db)["enabled"]:
                    raise ValueError("Use train on first.")
                db.execute("UPDATE training_state SET automatic=?", (int(automatic),))
        return self.status()

    def request_run(self):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            settings = state(db)
            if not settings["enabled"]:
                raise ValueError("Use train on first.")
            if settings["trial"]:
                raise ValueError("A silent trial is in progress. Answer samples or use cancel.")
            count = db.execute("SELECT count(DISTINCT activity_id) FROM activity_reviews").fetchone()[0]
            if count < MIN_REVIEWS:
                raise ValueError(f"{count}/{MIN_REVIEWS} reviewed activities. Keep answering samples.")
            if settings["generation"] - settings["last_generation"] < MIN_CHANGES:
                raise ValueError(f"Need {MIN_CHANGES} changes since the last comparison.")
            db.execute("""UPDATE training_state SET requested=1,next_check=0,
                reason='Queued for five idle minutes on AC power'""")
        return self.status()

    def cancel(self):
        with closing(self._connect()) as db, db:
            db.execute(
                """UPDATE training_state SET requested=0, trial=NULL,
                next_check=?, reason='Cancelled'""",
                (time.time() + WEEK,),
            )
            db.execute("DELETE FROM training_trials WHERE phase='shadow'")
        return self.status()

    def rollback(self):
        with closing(self._connect()) as db, db:
            rollback(db, "Rolled back. Automatic activation disabled.")
        return self.status()

    def forget_model(self):
        """Remove all derived models while keeping the user's explicit choices."""
        with closing(self._connect()) as db, db:
            db.execute(
                """UPDATE training_state SET active=NULL,previous=NULL,trial=NULL,
                requested=0,automatic=0,next_check=?,reason='Learned models removed'""",
                (time.time() + WEEK,),
            )
            for table in ("training_runs", "training_trials", "run_examples"):
                db.execute(f"DELETE FROM {table}")
        return self.status()

    def clear_reviews(self, *, confirm=False):
        """Explicitly delete review history and learning data, retaining recorded activities."""
        if confirm is not True:
            raise ValueError("This deletes all reviews and learned models. Use training clear confirm.")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for table in (
                "run_examples",
                "training_runs",
                "training_trials",
                "review_samples",
                "activity_reviews",
            ):
                db.execute(f"DELETE FROM {table}")
            db.execute("UPDATE prediction_details SET personal_label=NULL,matched_activity_id=NULL")
            db.execute("DELETE FROM training_state")
            db.execute("INSERT INTO training_state(id) VALUES (1)")
        return self.status()
