import tempfile
import unittest
from pathlib import Path

from activity_log import ActivityLog, Activity, SETTLE_SECONDS
from ml.predictions import predict
from review import command
from reviews import Reviews
from task_state import set_current_task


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
            predict(self.log.db, self.log.row_id, lambda *_: ("useful", 0.7))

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
