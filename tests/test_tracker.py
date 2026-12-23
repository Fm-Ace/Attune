"""Check tracker behavior"""

import asyncio
import importlib.util
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, call, patch


class TrackerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = (
            "psutil",
            "pywintypes",
            "win32api",
            "win32event",
            "win32gui",
            "win32process",
            "winerror",
        )
        cls.modules = {name: types.ModuleType(name) for name in names}
        cls.modules["pywintypes"].error = OSError
        with patch.dict(sys.modules, cls.modules):
            spec = importlib.util.find_spec("tracking.tracker")
            cls.tracker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.tracker)

    def tearDown(self):
        self.tracker.close_instance_handles()

    def test_mutex_error_prevents_database_startup(self):
        with (
            patch.object(self.modules["win32event"], "CreateEvent", create=True),
            patch.object(self.modules["win32event"], "CreateMutex", side_effect=OSError, create=True),
        ):
            with patch.dict(sys.modules, {"tracking.tracker": self.tracker}):
                spec = importlib.util.find_spec("attune")
                app = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(app)
            with (
                patch.object(app, "ActivityLog") as log,
                patch.object(app, "setup_logging") as setup_logging,
                patch.object(app.sys, "stdout", new=object()),
                patch.object(app.sys, "stderr", new=types.SimpleNamespace(write=Mock())) as stderr,
            ):
                self.assertEqual(app.main(), 1)
                log.assert_not_called()
                setup_logging.assert_not_called()
                stderr.write.assert_any_call(
                    "Could not check whether another copy of Attune is running."
                )

    def test_tracker_signals_readiness_only_after_initialization(self):
        with patch.dict(sys.modules, {"tracking.tracker": self.tracker}):
            spec = importlib.util.find_spec("attune")
            app = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(app)

        for failure in ("database", "media", None):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                ready = Path(directory) / "ready"

                def initialize_database(_, ready=ready, failure=failure):
                    # Readiness must not be published while initialization is in progress
                    self.assertFalse(ready.exists())
                    if failure == "database":
                        raise sqlite3.OperationalError("unavailable")
                    return Mock()

                def start_media(ready=ready, failure=failure):
                    self.assertFalse(ready.exists())
                    if failure == "media":
                        raise RuntimeError("unavailable")

                with (
                    patch.dict(os.environ, {"ATTUNE_READY_PATH": str(ready)}),
                    patch.object(app, "another_copy_is_running", return_value=False),
                    patch.object(app, "setup_logging"),
                    patch.object(app.signal, "signal"),
                    patch.object(app, "DB_PATH", Path(directory) / "attune.db"),
                    patch.object(app, "ActivityLog", side_effect=initialize_database),
                    patch.object(app, "MediaPlaybackMonitor", return_value=Mock(start=start_media)),
                    patch.object(app, "close_instance_handles"),
                    patch.object(app, "stop_requested", return_value=True),
                    patch.object(app, "print", create=True),
                    patch.object(app, "sys", types.SimpleNamespace(stdout=None, stderr=None)),
                    patch.object(app, "logger"),
                ):
                    if failure == "media":
                        with self.assertRaisesRegex(RuntimeError, "unavailable"):
                            app.main()
                    else:
                        self.assertEqual(app.main(), 1 if failure else 0)

                self.assertEqual(ready.is_dir(), failure is None)

    def test_startup_initializes_new_or_migrates_legacy_database(self):
        with patch.dict(sys.modules, {"tracking.tracker": self.tracker}):
            spec = importlib.util.find_spec("attune")
            app = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(app)

        for upgrade in (False, True):
            with self.subTest(upgrade=upgrade), tempfile.TemporaryDirectory() as directory:
                database = Path(directory) / "attune.db"
                legacy = database.with_name("focuscoach.db")
                expected = []
                if upgrade:
                    app.ActivityLog(legacy).close()
                    with closing(sqlite3.connect(legacy)) as db, db:
                        db.execute(
                            "INSERT INTO activity_log "
                            "(app, title, idle, start_time, end_time) "
                            "VALUES ('Editor', 'Legacy', 0, 1, 2)"
                        )
                    expected = [("Legacy",)]
                    before = legacy.read_bytes()

                with (
                    patch.object(app, "another_copy_is_running", return_value=False),
                    patch.object(app, "setup_logging"),
                    patch.object(app.signal, "signal"),
                    patch.object(app, "DB_PATH", database),
                    patch.object(app, "MediaPlaybackMonitor"),
                    patch.object(app, "close_instance_handles"),
                    patch.object(app, "stop_requested", return_value=True),
                    patch.object(app, "print", create=True),
                    patch.object(app, "sys", types.SimpleNamespace(stdout=None, stderr=None)),
                    patch.dict(os.environ, {"ATTUNE_READY_PATH": ""}),
                ):
                    self.assertEqual(app.main(), 0)

                with closing(sqlite3.connect(database)) as db:
                    self.assertEqual(db.execute("SELECT title FROM activity_log").fetchall(), expected)
                if upgrade:
                    self.assertEqual(legacy.read_bytes(), before)

    def test_windows_extension_case_does_not_change_app_identity(self):
        for name in ("EXCEL.EXE", "EXCEL.exe", "EXCEL"):
            with (
                patch.object(self.tracker, "get_active_window", return_value=(name, "report.xlsx")),
                patch.object(self.tracker, "get_idle_seconds", return_value=0),
            ):
                self.assertEqual(self.tracker.get_current_activity().app, "EXCEL")

    def test_browser_titles_have_no_second_value(self):
        clean = self.tracker.get_browser_title
        self.assertEqual(clean("CHROME.EXE", "Synthetic page - Google Chrome"), "Synthetic page")
        self.assertEqual(clean("editor.exe", "Synthetic document"), "Synthetic document")

    def test_ipc_names_match_legacy_tracker(self):
        self.assertEqual(self.tracker.MUTEX_NAME, "FocusCoach_SingleInstance")
        self.assertEqual(self.tracker.STOP_EVENT_NAME, "FocusCoach_Stop")

    def test_second_launch_signals_existing_instance_to_stop(self):
        event = object()
        self.tracker.STOP_EVENT_NAME = "Attune_Test_Stop"

        with (
            patch.object(
                self.modules["win32event"], "CreateEvent", return_value=event, create=True
            ) as create_event,
            patch.object(self.modules["win32event"], "CreateMutex", return_value=object(), create=True),
            patch.object(self.modules["win32event"], "SetEvent", create=True) as set_event,
            patch.object(self.modules["win32api"], "GetLastError", return_value=183, create=True),
            patch.object(self.modules["winerror"], "ERROR_ALREADY_EXISTS", 183, create=True),
        ):
            self.assertTrue(self.tracker.another_copy_is_running())

        create_event.assert_called_once_with(None, True, False, "Attune_Test_Stop")
        set_event.assert_called_once_with(event)

    def test_event_is_ready_before_the_mutex_is_visible(self):
        kernel = Mock()
        event = self.modules["win32event"]
        with (
            patch.object(event, "CreateEvent", kernel.create_event, create=True),
            patch.object(event, "CreateMutex", kernel.create_mutex, create=True),
            patch.object(self.modules["win32api"], "GetLastError", kernel.get_last_error, create=True),
            patch.object(self.modules["winerror"], "ERROR_ALREADY_EXISTS", 183, create=True),
        ):
            kernel.get_last_error.return_value = 0
            self.assertFalse(self.tracker.another_copy_is_running())

        self.assertEqual(
            kernel.mock_calls,
            [
                call.create_event(None, True, False, self.tracker.STOP_EVENT_NAME),
                call.create_mutex(None, False, self.tracker.MUTEX_NAME),
                call.get_last_error(),
            ],
        )

    def test_stop_requested_checks_the_shared_event(self):
        event = object()
        self.tracker._stop_event = event

        with (
            patch.object(self.modules["win32event"], "WAIT_OBJECT_0", 0, create=True),
            patch.object(
                self.modules["win32event"], "WaitForSingleObject", return_value=0, create=True
            ) as wait,
        ):
            self.assertTrue(self.tracker.stop_requested())

        wait.assert_called_once_with(event, 0)

    def test_playback_uses_exact_ids_and_expires_after_failed_reads(self):
        monitor = self.tracker.MediaPlaybackMonitor()
        manager = Mock()
        clock = Mock(return_value=10.0)
        results = []
        playback = types.SimpleNamespace(playback_status=1)
        playing = [
            types.SimpleNamespace(source_app_user_model_id=app_id, get_playback_info=lambda: playback)
            for app_id in ("CHROME.EXE", "Microsoft Edge")
        ]

        def get_sessions():
            if clock.return_value == 10.0:  # Let later polls fail to exercise cache expiry
                return playing
            raise OSError("media query failed")

        async def request_async():
            return manager

        async def advance_clock(_):
            clock.return_value += 2
            results.append(
                tuple(monitor.is_playing_for(app) for app in ("Chrome.exe", "MSEDGE.EXE", "rom.exe"))
            )
            if len(results) == 2:
                monitor._stop.set()

        manager.get_sessions.side_effect = get_sessions
        media = types.ModuleType("winrt.windows.media.control")
        media.GlobalSystemMediaTransportControlsSessionManager = types.SimpleNamespace(
            request_async=request_async
        )
        media.GlobalSystemMediaTransportControlsSessionPlaybackStatus = types.SimpleNamespace(PLAYING=1)
        with (
            patch.dict(sys.modules, {media.__name__: media}),
            patch.object(self.tracker, "time", types.SimpleNamespace(monotonic=clock)),
            patch.object(self.tracker, "asyncio", types.SimpleNamespace(sleep=advance_clock)),
        ):
            asyncio.run(monitor._watch())
        self.assertEqual(results, [(True, True, False), (False, False, False)])


if __name__ == "__main__":
    unittest.main()
