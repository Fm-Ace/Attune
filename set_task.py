"""Set, show, or clear the task that Attune records with new activities."""

import argparse
import sqlite3
import sys
from contextlib import closing, contextmanager
from pathlib import Path

from database_lock import database_startup_lock, require_tracker_stopped
from database_migration import SCHEMA_VERSION, migrate_database, prepare_schema
from task_state import get_current_task, set_current_task

BASE_DIR = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
DB_PATH = BASE_DIR / "attune.db"


@contextmanager
def task_database():
    """Open a short write transaction with the same migration checks as the CLI."""
    with database_startup_lock():
        needs_backup = not DB_PATH.exists() and DB_PATH.with_name("focuscoach.db").exists()
        if needs_backup:
            require_tracker_stopped(DB_PATH)
            migrate_database(DB_PATH)
        with closing(sqlite3.connect(DB_PATH, timeout=5)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if (
                not needs_backup
                and version < SCHEMA_VERSION
                and db.execute("SELECT 1 FROM sqlite_master WHERE name = 'activity_log'").fetchone()
            ):
                require_tracker_stopped(DB_PATH)
            prepare_schema(db)  # Do not recover open activity rows from this command
            yield db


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
        with task_database() as db:
            if args.show:
                task = get_current_task(db)
            else:
                set_current_task(db, task)
    except (OSError, sqlite3.Error) as error:
        print(f"Could not access the current task: {error}", file=sys.stderr)
        return 1

    if args.show:
        text = task if task is not None else "No current task."
        encoding = sys.stdout.encoding
        if encoding:
            text = text.encode(encoding, errors="backslashreplace").decode(encoding)
        print(text)
    else:
        print("Current task cleared." if args.clear else "Current task set.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
