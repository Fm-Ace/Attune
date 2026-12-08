"""Set, show, or clear the task that Attune records with new activities."""

import argparse
import sqlite3
import sys
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path

from database_migration import SCHEMA_VERSION, migrate_database, prepare_schema
from task_state import get_current_task, set_current_task

DB_PATH = Path(__file__).resolve().with_name("attune.db")


@contextmanager
def guard_upgrade(path: Path):
    if sys.platform != "win32":
        yield
        return

    import pywintypes
    import win32api
    import win32event
    import winerror

    from tracker import MUTEX_NAME

    # Do not change an old database while a tracker may still be writing to it
    try:
        mutex = win32event.CreateMutex(None, False, MUTEX_NAME)
        try:
            already_running = win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS
            if already_running:
                raise OSError(f"Stop the tracker before upgrading {path.name} and retry")
            yield
        finally:
            mutex.Close()
    except pywintypes.error as error:
        raise OSError("Could not check whether the tracker is running") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("task", nargs="?", help="Task to record with new activities")
    actions.add_argument("--show", action="store_true", help="Show the current task")
    actions.add_argument("--clear", action="store_true", help="Remove the current task")
    args = parser.parse_args(argv)

    task = args.task.strip() if args.task is not None else None
    if task == "":
        parser.error("task must not be empty; use --clear to remove it")

    try:
        if not DB_PATH.exists() and DB_PATH.with_name("focuscoach.db").exists():
            with guard_upgrade(DB_PATH):
                migrate_database(DB_PATH)
        with closing(sqlite3.connect(DB_PATH, timeout=5)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                old_table = version < SCHEMA_VERSION and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'activity_log'"
                ).fetchone()
                guard = guard_upgrade(DB_PATH) if old_table else nullcontext()
                with guard:
                    prepare_schema(db)  # Do not recover open activity rows from this command
                    if args.show:
                        task = get_current_task(db)
                    else:
                        set_current_task(db, task)
    except (OSError, sqlite3.Error) as error:
        print(f"Could not access the current task: {error}", file=sys.stderr)
        return 1

    if args.show:
        print(task if task is not None else "No current task.")
    else:
        print("Current task cleared." if args.clear else "Current task set.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
