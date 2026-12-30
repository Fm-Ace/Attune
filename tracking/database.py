"""Open the shared database for task changes and focus sessions"""

import sqlite3
import sys
from contextlib import closing, contextmanager
from pathlib import Path

from tracking.database_lock import database_startup_lock, require_tracker_stopped
from tracking.database_migration import SCHEMA_VERSION, migrate_database, prepare_schema

# Keep existing data beside the executable or in the source checkout
BASE_DIR = Path(__file__).resolve().parents[1]
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
if (BASE_DIR / "python312._pth").exists() and BASE_DIR.name == "engine":
    BASE_DIR = BASE_DIR.parent
DB_PATH = BASE_DIR / "attune.db"


# yield hands an open connection to the caller until its with block ends
@contextmanager
def task_database():
    """Open a short write transaction with the same migration checks as the CLI."""
    with database_startup_lock():
        needs_backup = not DB_PATH.exists() and DB_PATH.with_name("focuscoach.db").exists()
        if needs_backup:
            require_tracker_stopped(DB_PATH)
            migrate_database(DB_PATH)
        # closing releases the file and the inner db block commits or rolls back
        with closing(sqlite3.connect(DB_PATH, timeout=5)) as db, db:
            # Reserve the write lock before reading the current task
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
