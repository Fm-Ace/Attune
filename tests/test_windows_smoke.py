"""Check windows smoke behavior"""

import importlib.util
import io
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4


@unittest.skipUnless(sys.platform == "win32", "Requires Windows and the project dependencies")
class WindowsSmokeTests(unittest.TestCase):
    def test_upgrade_stops_legacy_tracker_before_migrating(self):
        import win32event

        import attune
        import run_attune
        from tracking import tracker

        suffix = uuid4().hex  # Isolate test IPC names from a live tracker
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(tracker, "MUTEX_NAME", f"{tracker.MUTEX_NAME}_{suffix}"),
            patch.object(tracker, "STOP_EVENT_NAME", f"{tracker.STOP_EVENT_NAME}_{suffix}"),
            patch.object(run_attune, "STOP_EVENT_NAME", f"{run_attune.STOP_EVENT_NAME}_{suffix}"),
            patch.object(attune, "DB_PATH", Path(directory) / "attune.db"),
            patch.object(attune, "setup_logging"),
            patch.object(attune.signal, "signal"),
            patch.object(attune, "MediaPlaybackMonitor"),
            redirect_stdout(io.StringIO()),
        ):
            legacy_db = Path(directory) / "focuscoach.db"
            attune.ActivityLog(legacy_db).close()
            # A legacy tracker owns both named objects until its database is closed.
            legacy_event = win32event.CreateEvent(None, True, False, f"FocusCoach_Stop_{suffix}")
            legacy_mutex = win32event.CreateMutex(None, False, f"FocusCoach_SingleInstance_{suffix}")
            try:
                with closing(sqlite3.connect(legacy_db)) as writer:
                    writer.execute(
                        "INSERT INTO activity_log "
                        "(app, title, idle, start_time, end_time) "
                        "VALUES ('Editor', 'Final legacy activity', 0, 1, 2)"
                    )
                    with patch.object(run_attune.subprocess, "Popen") as spawn:
                        self.assertEqual(run_attune.main(), 0)
                        spawn.assert_not_called()
                    self.assertEqual(
                        win32event.WaitForSingleObject(legacy_event, 0), win32event.WAIT_OBJECT_0
                    )
                    self.assertEqual(attune.main(), 0)
                    self.assertFalse(attune.DB_PATH.exists())
                    writer.commit()
            finally:
                legacy_mutex.Close()
                legacy_event.Close()

            with patch.object(attune, "stop_requested", return_value=True):
                self.assertEqual(attune.main(), 0)
            with closing(sqlite3.connect(attune.DB_PATH)) as migrated:
                self.assertEqual(
                    migrated.execute("SELECT title FROM activity_log").fetchall(),
                    [("Final legacy activity",)],
                )

    def test_startup_waits_for_task_command_upgrade(self):
        import attune
        import set_task
        from tracking import database, database_lock, tracker
        from tracking.task_state import get_current_task

        for legacy_backup in (True, False):
            with self.subTest(legacy_backup=legacy_backup), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "attune.db"
                old_path = path.with_name("focuscoach.db") if legacy_backup else path
                with closing(sqlite3.connect(old_path)) as db:
                    db.executescript("""
                        CREATE TABLE activity_log (id INTEGER PRIMARY KEY, start_time REAL,
                            end_time REAL, last_seen REAL, app TEXT, title TEXT, domain TEXT, idle INTEGER);
                        PRAGMA user_version = 1;
                    """)
                upgrade_paused = threading.Event()
                resume_upgrade = threading.Event()
                startup_waiting = threading.Event()
                original = database.migrate_database if legacy_backup else database.prepare_schema

                def pause_upgrade(
                    *args,
                    original=original,
                    upgrade_paused=upgrade_paused,
                    resume_upgrade=resume_upgrade,
                ):
                    original(*args)
                    upgrade_paused.set()
                    if not resume_upgrade.wait(5):
                        raise AssertionError("Test did not release the upgrade")

                @contextmanager
                def startup_lock(startup_waiting=startup_waiting):
                    startup_waiting.set()
                    with database_lock.database_startup_lock():
                        yield

                activity_log = attune.ActivityLog

                def open_activity_log(db_path, activity_log=activity_log):
                    log = activity_log(db_path)
                    self.assertEqual(get_current_task(log.db), "Test task")
                    return log

                suffix = uuid4().hex
                with (
                    patch.object(database_lock, "DATABASE_LOCK_NAME", f"Attune_Test_DB_{suffix}"),
                    patch.object(database_lock, "LOCK_TIMEOUT_MS", 8000),
                    patch.object(tracker, "MUTEX_NAME", f"Attune_Test_Tracker_{suffix}"),
                    patch.object(tracker, "STOP_EVENT_NAME", f"Attune_Test_Stop_{suffix}"),
                    patch.object(database, "DB_PATH", path),
                    patch.object(
                        database,
                        "migrate_database" if legacy_backup else "prepare_schema",
                        side_effect=pause_upgrade,
                    ),
                    patch.object(attune, "DB_PATH", path),
                    patch.object(attune, "database_startup_lock", startup_lock),
                    patch.object(attune, "setup_logging"),
                    patch.object(attune.signal, "signal"),
                    patch.object(attune, "MediaPlaybackMonitor"),
                    patch.object(attune, "stop_requested", return_value=True),
                    redirect_stdout(io.StringIO()) as output,
                    ThreadPoolExecutor(max_workers=2) as workers,
                ):
                    with patch.object(attune, "ActivityLog", side_effect=open_activity_log) as open_log:
                        try:
                            task = workers.submit(set_task.main, ["Test task"])
                            self.assertTrue(upgrade_paused.wait(5))
                            startup = workers.submit(attune.main)
                            self.assertTrue(startup_waiting.wait(5))
                            open_log.assert_not_called()
                            self.assertFalse(startup.done())
                        finally:
                            resume_upgrade.set()
                        self.assertEqual(task.result(timeout=8), 0)
                        self.assertEqual(startup.result(timeout=8), 0)
                        open_log.assert_called_once_with(path)
                    self.assertNotIn("Stop requested", output.getvalue())

    def test_second_process_uses_launcher_to_request_stop(self):
        from tracking import tracker

        mutex_name = f"Attune_Test_{uuid4().hex}"
        event_name = f"Attune_Stop_Test_{uuid4().hex}"
        with (
            patch.object(tracker, "MUTEX_NAME", mutex_name),
            patch.object(tracker, "STOP_EVENT_NAME", event_name),
        ):
            self.assertFalse(tracker.another_copy_is_running())
            try:
                child = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import sys, run_attune; "
                        "run_attune.STOP_EVENT_NAME = sys.argv[1]; "
                        "sys.exit(0 if run_attune.request_stop() else 1)",
                        event_name,
                    ],
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(child.returncode, 0, child.stderr)
                self.assertTrue(tracker.stop_requested())
            finally:
                tracker.close_instance_handles()

    def test_concurrent_launch_keeps_stop_requested_before_first_launch_returns(self):
        from tracking import tracker

        mutex_name = f"Attune_Test_{uuid4().hex}"
        event_name = f"Attune_Stop_Test_{uuid4().hex}"
        real_get_last_error = tracker.win32api.GetLastError

        def request_stop_after_mutex_creation():
            error = real_get_last_error()  # Save the mutex result before launching the competing process
            child = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; from tracking import tracker; "
                    "tracker.MUTEX_NAME, tracker.STOP_EVENT_NAME = sys.argv[1:]; "
                    "try_result = tracker.another_copy_is_running(); "
                    "tracker.close_instance_handles(); sys.exit(0 if try_result else 1)",
                    mutex_name,
                    event_name,
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=10,
            )
            self.assertEqual(child.returncode, 0, child.stderr)
            return error

        with (
            patch.object(tracker, "MUTEX_NAME", mutex_name),
            patch.object(tracker, "STOP_EVENT_NAME", event_name),
            patch.object(
                tracker.win32api, "GetLastError", side_effect=request_stop_after_mutex_creation
            ),
        ):
            try:
                self.assertFalse(tracker.another_copy_is_running())
                self.assertTrue(tracker.stop_requested())
            finally:
                tracker.close_instance_handles()

    def test_optional_media_bindings_import(self):
        if importlib.util.find_spec("winrt") is None:
            self.skipTest("Install requirements.txt to check the optional bindings")
        from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager

        self.assertTrue(callable(GlobalSystemMediaTransportControlsSessionManager.request_async))


if __name__ == "__main__":
    unittest.main()
