"""Check set task behavior"""

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, closing, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import set_task
from tracking import database
from tracking.activity_log import Activity, ActivityLog
from tracking.task_state import get_current_task

ROOT = Path(__file__).resolve().parents[1]


class SetTaskTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.project = self.root / "project"
        self.project.mkdir()
        shutil.copyfile(ROOT / "set_task.py", self.project / "set_task.py")
        shutil.copytree(
            ROOT / "tracking", self.project / "tracking", ignore=shutil.ignore_patterns("__pycache__")
        )
        self.database = self.project / "attune.db"

    def run_task(self, *args, code=0, encoding=None):
        # Run each command in a fresh process outside the script directory
        result = subprocess.run(
            [sys.executable, str(self.project / "set_task.py"), *args],
            cwd=self.root,
            capture_output=True,
            check=False,
            text=True,
            timeout=15,
            encoding=encoding,
            env={**os.environ, "PYTHONIOENCODING": encoding} if encoding else None,
        )
        self.assertEqual(result.returncode, code, result.stderr)
        return result

    def test_persistence_and_clear_before_startup(self):
        self.run_task("  Test task  ")
        self.assertFalse((self.root / "attune.db").exists())
        self.assertEqual(self.run_task("--show").stdout.strip(), "Test task")
        self.run_task("  ", code=2)
        self.run_task("--clear", "Other", code=2)
        self.assertEqual(self.run_task("--show").stdout.strip(), "Test task")
        log = ActivityLog(self.database)
        log.close()
        self.assertEqual(self.run_task("--show").stdout.strip(), "Test task")
        self.run_task("--clear")
        self.assertEqual(self.run_task("--show").stdout.strip(), "No current task.")
        with closing(sqlite3.connect(self.database)) as db:
            self.assertIsNone(get_current_task(db))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM app_state").fetchone()[0], 0)

    def test_show_escapes_unicode_only_when_output_cannot_encode_it(self):
        task = "数学"
        self.run_task(task, encoding="cp1252")
        self.assertEqual(self.run_task("--show", encoding="cp1252").stdout.strip(), r"\u6570\u5b66")
        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual(get_current_task(db), task)
        self.assertEqual(self.run_task("--show", encoding="utf-8").stdout.strip(), task)

    def test_same_window_task_changes_settle_and_clear_without_recovery(self):
        log = ActivityLog(self.database)
        self.addCleanup(log.close)
        activity = Activity("Editor", "tracker.py")

        self.run_task("First task")
        log.record(activity, 100)
        self.assertIsNone(log.record(activity, 102))
        started = log.record(activity, 103)
        self.assertEqual(started.task_context, "First task")
        self.assertNotIn("First task", str(started))

        self.run_task("Brief change")
        self.assertIsNone(log.record(activity, 103.5))
        self.run_task("First task")
        self.assertIsNone(log.record(activity, 104))
        self.assertIsNone(log.record(activity, 105))

        self.run_task("Second task")
        self.assertIsNone(log.record(activity, 106))
        self.assertIsNone(log.record(activity, 107))
        self.assertEqual(log.record(activity, 109).task_context, "Second task")

        self.run_task("--clear")
        self.assertIsNone(log.record(activity, 110))
        self.assertIsNone(log.record(activity, 113).task_context)
        self.assertEqual(
            log.db.execute(
                "SELECT app, title, start_time, end_time, task_context FROM activity_log ORDER BY id"
            ).fetchall(),
            [
                ("Editor", "tracker.py", 100, 106, "First task"),
                ("Editor", "tracker.py", 106, 110, "Second task"),
                ("Editor", "tracker.py", 110, None, None),
            ],
        )

    def test_prelaunch_command_migrates_v1_copy_and_preserves_every_other_field(self):
        legacy = self.database.with_name("focuscoach.db")
        with closing(sqlite3.connect(legacy)) as db, db:
            db.executescript("""
                PRAGMA user_version = 1;
                CREATE TABLE activity_log (
                    id INTEGER PRIMARY KEY, app TEXT NOT NULL, title TEXT NOT NULL,
                    domain TEXT NOT NULL, idle INTEGER NOT NULL, start_time REAL NOT NULL,
                    end_time REAL, last_seen REAL
                );
                CREATE INDEX idx_activity_log_start ON activity_log(start_time);
                INSERT INTO activity_log VALUES (17, 'Editor', 'Old note', 'unused', 0, 10, 15, 14);
                INSERT INTO activity_log VALUES (18, 'Editor', 'Open note', '', 1, 20, NULL, 22);
            """)
        original = legacy.read_bytes()
        with ExitStack() as stack:
            if sys.platform == "win32":
                stack.enter_context(patch("tracking.tracker.MUTEX_NAME", f"Attune_Test_{uuid4().hex}"))
            stack.enter_context(patch.object(database, "DB_PATH", self.database))
            stack.enter_context(redirect_stdout(StringIO()))
            self.assertEqual(set_task.main(["New task"]), 0)

        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (2,))
            columns = {row[1]: row[2] for row in db.execute("PRAGMA table_info(activity_log)")}
            self.assertNotIn("domain", columns)
            self.assertEqual(columns["task_context"], "TEXT")
            self.assertEqual(
                db.execute(
                    "SELECT id, app, title, idle, start_time, end_time, last_seen, task_context "
                    "FROM activity_log ORDER BY id"
                ).fetchall(),
                [
                    (17, "Editor", "Old note", 0, 10, 15, 14, None),
                    (18, "Editor", "Open note", 1, 20, None, 22, None),
                ],
            )
            self.assertEqual(
                db.execute("PRAGMA index_info(idx_activity_log_start)").fetchone()[2], "start_time"
            )
            self.assertEqual(get_current_task(db), "New task")
        self.assertEqual(legacy.read_bytes(), original)
