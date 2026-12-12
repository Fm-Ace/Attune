"""Preserve the previous activity database on the first Attune start."""

import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from task_state import ensure_state_table

SCHEMA_VERSION = 2


def migrate_database(destination: Path) -> None:
    source = destination.with_name("focuscoach.db")
    if destination.exists():  # Never replace data the new tracker may already have recorded
        return
    try:
        source.stat()
    except FileNotFoundError:
        return

    def check_lock(status, _remaining, _total):
        # Abort the backup instead of waiting for the old tracker indefinitely
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise sqlite3.OperationalError("Legacy database is busy; stop the old tracker and retry.")

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".attune-migration-") as directory:
        snapshot = Path(directory) / "snapshot.db"  # Keep partial backups out of the live database path
        with (
            # Open the source read only so the backup cannot write to it
            closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as old,
            closing(sqlite3.connect(snapshot)) as new,
        ):
            old.backup(new, progress=check_lock)  # SQLite also copies committed data still in the WAL
            # Reject a damaged snapshot before it can become the live database
            if new.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise sqlite3.DatabaseError("Legacy database failed its integrity check.")

        # Publish only a complete snapshot, without replacing a concurrent winner.
        try:
            if os.name == "nt":
                os.rename(snapshot, destination)  # Windows rename leaves an existing file alone
            else:
                os.link(snapshot, destination)  # A hard link will not replace an existing file
        except FileExistsError:
            pass


def prepare_schema(db: sqlite3.Connection) -> None:
    """Initialize or upgrade the database inside the caller's write transaction."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise sqlite3.OperationalError("Database schema is newer than this version of Attune")
    ensure_state_table(db)
    if version == SCHEMA_VERSION:
        return

    db.execute(
        """
        CREATE TABLE IF NOT EXISTS activity_log (
            id         INTEGER PRIMARY KEY,
            start_time REAL    NOT NULL,
            end_time   REAL,
            last_seen  REAL,
            app        TEXT    NOT NULL,
            title      TEXT    NOT NULL,
            task_context TEXT,
            idle       INTEGER NOT NULL
        )
        """
    )

    # Databases made by older versions don't have the last_seen column.
    columns = {row[1] for row in db.execute("PRAGMA table_info(activity_log)")}
    if "last_seen" not in columns:
        db.execute("ALTER TABLE activity_log ADD COLUMN last_seen REAL")

    if "task_context" not in columns:
        db.execute("ALTER TABLE activity_log ADD COLUMN task_context TEXT")
    if "domain" in columns:
        db.execute("ALTER TABLE activity_log DROP COLUMN domain")

    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_activity_log_start "
        "ON activity_log (start_time)"
    )
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
