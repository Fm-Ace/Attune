"""Check reviews behavior"""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from ml.confidence import model_confidence
from ml.predictions import predict
from ml.reviews import Reviews
from review import command
from tracking.activity_log import SETTLE_SECONDS, Activity, ActivityLog
from tracking.task_state import set_current_task


class ReviewTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "attune.db"
        self.log = ActivityLog(self.path)
        self.addCleanup(self.log.close)
        self.reviews = Reviews(self.path)
        for at, task in [(100, "Learn guitar"), (110, "Study geometry")]:
            with self.log.db:
                set_current_task(self.log.db, task)
            activity = Activity("Chrome", "Guitar chords")
            self.log.record(activity, at)
            self.log.record(activity, at + SETTLE_SECONDS)
            predict(self.log.db, self.log.row_id, lambda *_: ("useful", 0.7, 0.2))

    def test_correct_confirm_and_undo_across_connections(self):
        self.assertIn("Study geometry", command(self.reviews, "#2"))
        self.assertIn("distracting", command(self.reviews, "2 d"))
        command(self.reviews, "2 distracting")
        command(self.reviews, "2 N")
        other = Reviews(self.path)
        self.assertEqual(other.recent(1)[0]["label"], "neutral")
        self.assertEqual(other.undo(2)["label"], "distracting")
        self.assertEqual(other.undo(2)["label"], "useful")
        self.assertIsNone(self.reviews.get(2)["review"])
        self.assertIsNone(self.reviews.get(1)["review"])
        command(other, "1 ok")
        self.assertEqual(self.reviews.get(1)["review"], "useful")
        self.assertIsNotNone(self.reviews.get(1)["reviewed_at"])
        self.assertIn("model: useful", command(other, "recent"))

    def test_invalid_commands_leave_data_untouched(self):
        for line in ("2 undo", "55 u", "0 d", "2 wrong", "2 u 1", "xyz", "9" * 24):
            with self.subTest(line=line), self.assertRaises(ValueError):
                command(self.reviews, line)
        self.assertTrue(all(row["review"] is None for row in self.reviews.recent()))

    def repeat(self, task="Learn guitar", app="Chrome", title="Guitar chords"):
        at = 120 + self.log.row_id * 10
        with self.log.db:
            set_current_task(self.log.db, task)
        activity = Activity(app, title)
        self.log.record(activity, at)
        self.log.record(activity, at + SETTLE_SECONDS)
        predict(self.log.db, self.log.row_id, lambda *_: ("useful", 0.7, 0.6))
        return self.reviews.get(self.log.row_id)

    def test_exact_match_only_and_latest_review_wins(self):
        self.reviews.save(1, "distracting")
        self.assertEqual(self.repeat(app="Edge")["source"], "model")
        self.assertEqual(self.repeat(title="Chords")["source"], "model")
        self.assertEqual(self.repeat(task="Study geometry")["source"], "model")
        row = self.repeat()
        self.assertEqual(row["label"], "distracting")
        self.assertEqual(row["matched_activity_id"], 1)
        self.assertEqual(row["prediction"], "useful")
        self.assertIsNone(row["confidence"])
        self.assertAlmostEqual(row["model_confidence"], 0.95)
        self.assertIn("from #1", command(self.reviews, str(row["id"])))
        self.assertEqual(self.reviews.save(row["id"], "confirm")["review"], "distracting")
        self.reviews.save(row["id"], "neutral")
        self.repeat(title="Another")
        self.assertEqual(self.repeat()["label"], "neutral")
        self.reviews.undo(row["id"])
        self.reviews.undo(row["id"])
        self.reviews.undo(1)
        self.repeat(title="Another")
        self.assertEqual(self.repeat()["source"], "model")
        self.assertEqual(self.reviews.get(row["id"])["label"], "distracting")

    def test_confidence_depends_on_direction_and_preserves_saved_scores(self):
        self.assertGreater(model_confidence(0.02), model_confidence(-0.02))
        for sign in (-1, 1):
            scores = [model_confidence(sign * i / 100) for i in range(1, 200)]
            self.assertEqual(scores, sorted(scores))
            self.assertLessEqual(max(scores), 0.95)
        with self.log.db:
            self.log.db.execute(
                "UPDATE prediction_details SET model_confidence = ? WHERE activity_id = 1", (64 / 98,)
            )
        self.assertEqual(Reviews(self.path).get(1)["confidence"], 64 / 98)
        self.assertIn("~65%", command(self.reviews, "1"))

    def test_confidence_and_old_database(self):
        for margin, expected in [(None, None), (0, 0.70), (-0.2, 0.70), (0.5, 0.90)]:
            self.assertEqual(model_confidence(margin), expected)
        self.assertEqual(self.reviews.get(1)["confidence"], 0.80)
        self.assertIsNone(self.reviews.save(1, "neutral")["confidence"])
        with sqlite3.connect(self.path) as db:
            db.execute("DROP TABLE prediction_details")
        db.close()
        old = Reviews(self.path)
        self.assertIsNone(old.get(2)["confidence"])
        self.assertIn("unrated", command(old, "2"))
        self.assertEqual(old.get(1)["label"], "neutral")
