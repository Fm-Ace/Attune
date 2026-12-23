"""Launch Attune as a background process and toggle it with repeated runs"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pywintypes
import win32con
import win32event
import winerror

from tracking.database import BASE_DIR
from tracking.tracker import STOP_EVENT_NAME

ATTUNE_PATH = BASE_DIR / "attune.py"
LOG_PATH = BASE_DIR / "attune.log"
STARTUP_LOG_PATH = BASE_DIR / "attune.startup.log"
STARTUP_TIMEOUT = 5.0
POLL_INTERVAL = 0.05


def _open_stop_event(access: int):
    """Open the tracker event, returning None when no tracker has created it."""
    try:
        return win32event.OpenEvent(access, False, STOP_EVENT_NAME)
    except pywintypes.error as error:
        error_code = getattr(error, "winerror", None)
        if error_code is None and error.args:
            error_code = error.args[0]  # Some Windows exceptions expose the code only in their arguments
        if error_code == winerror.ERROR_FILE_NOT_FOUND:  # Other errors must block startup
            return None
        raise


def is_running() -> bool:
    event = _open_stop_event(win32con.SYNCHRONIZE)
    if event is None:
        return False
    event.Close()
    return True


def request_stop() -> bool:
    """Ask an existing tracker to stop; return False when none is running."""
    event = _open_stop_event(win32con.EVENT_MODIFY_STATE)
    if event is None:
        return False

    try:
        win32event.SetEvent(event)  # Ask the tracker to shut down through its cleanup path
    finally:
        event.Close()

    return True


def wait_for_start(child: subprocess.Popen, ready_path: Path) -> bool:
    """Wait for this child to finish initializing."""
    deadline = time.monotonic() + STARTUP_TIMEOUT  # Wall clock changes must not alter the wait

    while child.poll() is None and time.monotonic() < deadline:
        if ready_path.is_dir():
            return child.poll() is None  # A child that exited after signaling is no longer ready
        time.sleep(POLL_INTERVAL)

    return False


def main(*, start_only=False) -> int:
    """Start the tracker, or request a graceful stop when it is already running."""
    try:
        if not start_only and request_stop():
            print("Stop requested. Attune is shutting down.")
            return 0

        with tempfile.TemporaryDirectory(prefix="attune-") as directory:
            ready_path = Path(directory) / "ready"  # Only this child can report its own readiness
            with STARTUP_LOG_PATH.open("ab") as diagnostics:
                child = subprocess.Popen(
                    [sys.executable, "--tracker" if getattr(sys, "frozen", False) else str(ATTUNE_PATH)],
                    cwd=BASE_DIR,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=diagnostics,  # Capture failures before the tracker can open its normal log
                    env={**os.environ, "ATTUNE_READY_PATH": str(ready_path)},
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            started = False
            exit_code = None
            try:
                started = wait_for_start(child, ready_path)
            finally:
                if not started:
                    exit_code = child.poll()
                    if exit_code is None:
                        child.terminate()
                    child.wait()  # Reap both early exits and children terminated on timeout
    except (OSError, pywintypes.error) as error:
        print(f"Could not start or stop Attune: {error}", file=sys.stderr)
        return 1

    if started:
        print("Attune started. Run the launcher again to stop it.")
        return 0

    if exit_code is None:
        reason = "did not become ready in time"
    else:
        reason = f"exited with code {exit_code} before becoming ready"
    print(
        f"Attune {reason}. Check {STARTUP_LOG_PATH} and {LOG_PATH}.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
