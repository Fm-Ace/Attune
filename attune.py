"""Run the tracker and optionally predict labels"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sqlite3
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from ml.predictions import Predictions
from review import start_terminal
from tracking.activity_log import SETTLE_SECONDS, Activity, ActivityLog
from tracking.database import BASE_DIR, DB_PATH
from tracking.database_lock import database_startup_lock
from tracking.database_migration import migrate_database
from tracking.tracker import (
    MediaPlaybackMonitor,
    another_copy_is_running,
    close_instance_handles,
    get_current_activity,
    stop_requested,
)

LOG_PATH = BASE_DIR / "attune.log"
CHECK_INTERVAL = 0.5

logger = logging.getLogger("attune")


def setup_logging() -> None:
    """Show important warnings and keep a small log file for troubleshooting."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root.addHandler(console)

    # Rotate older logs when the active file reaches one megabyte
    file = RotatingFileHandler(
        LOG_PATH,
        maxBytes=1_000_000,
        backupCount=2,
        encoding="utf-8",
    )
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(file)


def stop_on_signal(_signum, _frame) -> None:
    """Use the normal cleanup path when Windows asks the program to stop."""
    raise KeyboardInterrupt


def read_activity(media: MediaPlaybackMonitor) -> Activity | None:
    """Read the current activity without letting a Windows hiccup stop tracking."""
    try:
        return get_current_activity(media)
    # Windows can briefly refuse access while windows or processes are changing.
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Could not read the active window")
        return None


def show_activity(activity, row_id, predictions):
    """Print the ID before queuing work so a delayed result is easy to match."""
    logger.info("%s", activity)
    if not predictions:
        print(activity)
        return

    print(f"#{row_id} {activity}")
    if activity.idle:
        return
    if not activity.task_context:
        print(f"#{row_id} Set a task to get predictions.")
    elif not activity.title.strip():
        print(f"#{row_id} No prediction (empty window title).")
    else:
        predictions.submit(row_id)


def start_predictions():
    """Only load the model when the user requests it"""
    if os.environ.get("ATTUNE_ML") != "1":
        return None

    # A background launch has no keyboard input
    if sys.stdin and sys.stdin.isatty():
        try:
            start_terminal(DB_PATH)
        except sqlite3.Error:
            logger.exception("Could not start reviews. Use review.py to retry.")

    print("Loading the local activity classifier...")
    worker = Predictions(DB_PATH)
    worker.start()
    return worker


def track_windows(log, media, predictions):
    """Send only saved changes to the prediction worker"""
    while not stop_requested():
        # Check twice per second; ActivityLog filters out very short app switches.
        started = log.record(read_activity(media))
        if started:
            show_activity(started, log.row_id, predictions)
        time.sleep(CHECK_INTERVAL)


def main() -> int:
    """Start Attune; launching it again requests a graceful stop."""
    # Some Windows terminals use an encoding that cannot print every page title.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    try:
        already_running = another_copy_is_running()
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1

    if already_running:  # The existing tracker owns the database and handles shutdown
        print("Stop requested. Attune is shutting down.")
        close_instance_handles()
        return 0

    setup_logging()
    print("Starting Attune...")
    logger.info("Starting Attune.")

    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop_on_signal)

    try:
        with database_startup_lock():
            migrate_database(DB_PATH)
            log = ActivityLog(DB_PATH)
    except (OSError, sqlite3.Error) as error:
        print(f"Could not open the database: {error}")
        logger.exception("Could not open the activity database")
        close_instance_handles()
        return 1

    media = MediaPlaybackMonitor()
    media_started = False
    predictions = None

    try:
        # Keep media checks separate so they never slow down activity tracking.
        media.start()
        media_started = True
        predictions = start_predictions()
        print("Attune is running.")
        print(f"A change is saved after {SETTLE_SECONDS} seconds.")
        print("With media detection enabled, playback in the foreground counts as active time.")
        print(f"Database: {DB_PATH}")
        print("Run Attune again or press Ctrl+C to stop.\n")
        logger.info("Attune is running. Database: %s", DB_PATH)

        ready_path = os.environ.get("ATTUNE_READY_PATH")
        if ready_path:
            Path(ready_path).mkdir()  # The log is open and the media thread start call returned

        track_windows(log, media, predictions)

    except KeyboardInterrupt:
        pass  # Finish pending predictions before announcing shutdown.

    finally:
        # Close the database, background thread, and named Windows handles.
        log.close()
        if media_started:
            media.stop()
        if predictions:
            predictions.close()
        close_instance_handles()

    print("\nAttune stopped.")
    logger.info("Attune stopped.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ml", action="store_true", help="Enable local predictions and review commands."
    )
    if parser.parse_args().ml:
        os.environ["ATTUNE_ML"] = "1"
    sys.exit(main())
