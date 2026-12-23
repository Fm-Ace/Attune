"""Check launcher behavior"""

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import run_attune


class LauncherTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(run_attune, "BASE_DIR", Path(directory)))
        self.enterContext(patch.object(run_attune, "STARTUP_LOG_PATH", Path(directory) / "startup.log"))

    def test_existing_tracker_receives_stop_without_spawning_another(self):
        with (
            patch.object(run_attune, "request_stop", return_value=True),
            patch.object(run_attune.subprocess, "Popen") as popen,
        ):
            self.assertEqual(run_attune.main(), 0)

        popen.assert_not_called()

    def test_new_tracker_is_spawned_and_launcher_waits_for_ready_signal(self):
        with (
            patch.object(run_attune, "request_stop", return_value=False),
            patch.object(run_attune.subprocess, "Popen") as popen,
            patch.object(run_attune, "wait_for_start", return_value=True) as wait_for_start,
        ):
            self.assertEqual(run_attune.main(), 0)

        popen.assert_called_once()
        child = popen.return_value
        child_env = popen.call_args.kwargs["env"]
        ready_path = Path(child_env["ATTUNE_READY_PATH"])
        # Check that the launcher waits for the marker it passed to this child
        wait_for_start.assert_called_once_with(child, ready_path)
        child.terminate.assert_not_called()
        child.wait.assert_not_called()
        for stream in ("stdin", "stdout"):
            self.assertEqual(popen.call_args.kwargs[stream], run_attune.subprocess.DEVNULL)

    def test_launcher_leaves_migration_to_tracker(self):
        legacy = run_attune.BASE_DIR / "focuscoach.db"
        legacy.write_bytes(b"not opened by the launcher")
        with (
            patch.object(run_attune, "request_stop", return_value=False),
            patch.object(run_attune.subprocess, "Popen") as popen,
            patch.object(run_attune, "wait_for_start", return_value=True),
        ):
            self.assertEqual(run_attune.main(), 0)

        popen.assert_called_once()
        self.assertFalse((run_attune.BASE_DIR / "attune.db").exists())

    def test_startup_timeout_stops_and_reaps_child(self):
        with (
            patch.object(run_attune, "request_stop", return_value=False),
            patch.object(run_attune.subprocess, "Popen") as popen,
            patch.object(run_attune, "wait_for_start", return_value=False),
        ):
            child = popen.return_value
            child.poll.return_value = None

            self.assertEqual(run_attune.main(), 1)

        self.assertEqual(child.method_calls, [call.poll(), call.terminate(), call.wait()])

    def test_stop_event_does_not_count_as_startup_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "ready"
            with (
                patch.object(run_attune, "_open_stop_event", return_value=object()) as stop,
                patch.object(run_attune.time, "sleep") as sleep,
                patch.object(run_attune.time, "monotonic", side_effect=[0, 0, 10]),
                patch.object(run_attune.subprocess, "Popen") as popen,
            ):
                child = popen.return_value
                child.poll.return_value = None
                self.assertFalse(run_attune.wait_for_start(child, ready))
                sleep.assert_called_once()
                stop.assert_not_called()  # The shared stop event cannot prove this child initialized

    def test_signal_from_running_child_counts_as_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "ready"
            ready.mkdir()
            with patch.object(run_attune.subprocess, "Popen") as popen:
                child = popen.return_value
                child.poll.return_value = None
                self.assertTrue(run_attune.wait_for_start(child, ready))
                child.poll.return_value = 7  # Even a ready marker is stale once the child exits
                self.assertFalse(run_attune.wait_for_start(child, ready))

    def test_early_exit_records_diagnostics_and_reaps_without_terminating(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child_script = root / "fail.py"
            child_script.write_text("raise RuntimeError('startup diagnostic')", encoding="utf-8")
            diagnostics = root / "startup.log"
            seen = []
            launch = subprocess.Popen

            def spawn(*args, **kwargs):
                child = launch(*args, **kwargs)
                seen.append(child)
                return child

            with (
                patch.object(run_attune, "request_stop", return_value=False),
                patch.object(run_attune, "ATTUNE_PATH", child_script),
                patch.object(run_attune, "STARTUP_LOG_PATH", diagnostics, create=True),
                patch.object(run_attune.subprocess, "Popen", side_effect=spawn),
                contextlib.redirect_stderr(io.StringIO()) as errors,
            ):
                self.assertEqual(run_attune.main(), 1)

            self.assertEqual(seen[0].returncode, 1)
            self.assertIn("startup diagnostic", diagnostics.read_text(encoding="utf-8"))
            self.assertIn("exited with code 1", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
