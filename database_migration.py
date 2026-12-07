"""Preserve the previous activity database on the first Attune start."""

import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


def migrate_database(destination: Path) -> None:
    source = destination.with_name("focuscoach.db")
    if destination.exists():  # The new database may already contain activity absent from the legacy file.
        return
    try:
        source.stat()
    except FileNotFoundError:
        return

    def check_lock(status, _remaining, _total):
        # Abort the backup instead of waiting for the old tracker indefinitely.
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise sqlite3.OperationalError("Legacy database is busy; stop the old tracker and retry.")

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".attune-migration-") as directory:
        snapshot = Path(directory) / "snapshot.db"
        with (
            # Open the source read only so the backup cannot write to it.
            closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as old,
            closing(sqlite3.connect(snapshot)) as new,
        ):
            old.backup(new, progress=check_lock)  # SQLite also copies committed data still in the WAL.
            if new.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise sqlite3.DatabaseError("Legacy database failed its integrity check.")

        # Publish only a complete snapshot, without replacing a concurrent winner.
        try:
            if os.name == "nt":
                # On Windows, rename fails if the destination already exists.
                os.rename(snapshot, destination)
            else:
                # A hard link publishes without replacing the destination on POSIX.
                os.link(snapshot, destination)
        except FileExistsError:
            pass
