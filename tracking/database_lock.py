"""Keep two processes from changing the database at startup"""

import sys
from contextlib import contextmanager

DATABASE_LOCK_NAME = "Attune_DatabaseStartup"
LOCK_TIMEOUT_MS = 4000  # Report a busy database before the background launcher times out


@contextmanager
def database_startup_lock():
    """Use a Windows mutex so separate commands cannot migrate the same file at once."""
    if sys.platform != "win32":
        yield
        return

    import pywintypes
    import win32event

    try:
        mutex = win32event.CreateMutex(None, False, DATABASE_LOCK_NAME)
        try:
            result = win32event.WaitForSingleObject(mutex, LOCK_TIMEOUT_MS)
            if result not in (win32event.WAIT_OBJECT_0, win32event.WAIT_ABANDONED):
                raise OSError("Database startup is busy; retry shortly")
            try:
                yield
            finally:
                win32event.ReleaseMutex(mutex)
        finally:
            mutex.Close()
    except pywintypes.error as error:
        raise OSError("Could not synchronize database startup") from error


def require_tracker_stopped(path):
    if sys.platform != "win32":
        return

    import pywintypes
    import win32con
    import win32event
    import winerror

    from tracking.tracker import MUTEX_NAME

    # Only real trackers publish the presence mutex
    try:
        mutex = win32event.OpenMutex(win32con.SYNCHRONIZE, False, MUTEX_NAME)
    except pywintypes.error as error:
        if error.winerror == winerror.ERROR_FILE_NOT_FOUND:
            return
        raise OSError("Could not check whether the tracker is running") from error
    mutex.Close()
    raise OSError(f"Stop the tracker before upgrading {path.name} and retry")
