"""Check dashboard totals with synthetic windows"""

import sqlite3
import unittest
from datetime import datetime

from ml.schema import prepare
from tracking.database_migration import prepare_schema
from tracking.insights import summarize


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        prepare_schema(self.db)
        self.now = datetime(2026, 12, 23, 12)
        self.midnight = self.now.replace(hour=0).timestamp()
        self.db.execute(
            """INSERT INTO activity_log(id,start_time,end_time,app,title,task_context,idle)
        VALUES (1,?,?,'Editor','Example','Study',0)""",
            (self.midnight - 60, self.midnight + 120),
        )

    def test_split_midnight(self):
        days = summarize(self.db, self.now)
        self.assertEqual(len(days), 14)
        self.assertEqual(days[-2]["unknown"], 60)
        self.assertEqual(days[-1]["goals"]["Study"], 120)

    def test_exclude_idle(self):
        self.db.execute("UPDATE activity_log SET idle=1")
        self.assertFalse(summarize(self.db, self.now)[-1]["apps"])

    def test_use_heartbeat(self):
        self.db.execute("UPDATE activity_log SET end_time=NULL,last_seen=?", (self.midnight + 80,))
        self.assertEqual(summarize(self.db, self.now)[-1]["unknown"], 80)

    def test_corrections_and_hidden_predictions(self):
        prepare(self.db)
        self.db.execute("INSERT INTO activity_predictions VALUES(1,'useful',1,'test')")
        self.assertEqual(summarize(self.db, self.now)[-1]["useful"], 120)
        self.db.execute("INSERT INTO activity_reviews(activity_id,label) VALUES(1,'neutral')")
        self.assertEqual(summarize(self.db, self.now)[-1]["neutral"], 120)
        self.db.execute("INSERT INTO review_samples VALUES(1,0,1,'pending',NULL)")
        self.assertEqual(summarize(self.db, self.now)[-1]["unknown"], 120)
