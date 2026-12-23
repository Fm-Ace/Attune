"""Check predictions behavior"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ml.predictions import Predictions
from tracking.activity_log import SETTLE_SECONDS, Activity, ActivityLog
from tracking.task_state import set_current_task


class PredictionTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "activity.db"
        self.log = ActivityLog(self.path)
        self.addCleanup(self.log.close)

    def record(self, task, at, idle=False):
        with self.log.db:
            set_current_task(self.log.db, task)
        activity = Activity("Chrome", "Python web scraping tutorial", idle=idle)
        self.log.record(activity, at)
        self.assertIsNotNone(self.log.record(activity, at + SETTLE_SECONDS))
        return self.log.row_id

    def run_worker(self):
        first = self.record("Learn Python web scraping", 100)
        second = self.record("Write a wedding speech", 105)
        idle = self.record("Write a wedding speech", 110, True)
        missing = self.record(None, 115)
        whitespace = self.record("\t\n", 120)
        worker = Predictions(self.path)
        worker.start()
        for row_id in (first, second, idle, missing, whitespace, first):
            worker.submit(row_id)
        worker.close()
        rows = self.log.db.execute(
            "SELECT activity_id, label FROM activity_predictions ORDER BY activity_id"
        ).fetchall()
        self.assertEqual(rows, [(first, "useful"), (second, "distracting")])

    def test_worker_uses_saved_task_and_skips_idle_and_missing_tasks(self):
        def classify(app, title, task):
            return ("useful", 0.9, 0.7) if "Python" in task else ("distracting", 0.5, -0.3)

        with patch("ml.predictions.load_classifier", return_value=classify):
            self.run_worker()

    @unittest.skipUnless(os.environ.get("ATTUNE_TEST_MODEL") == "1", "Needs local BGE weights")
    def test_local_model(self):
        self.run_worker()
