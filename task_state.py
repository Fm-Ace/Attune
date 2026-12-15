"""Read and write the current task using the caller's SQLite connection."""

import sqlite3


def ensure_state_table(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS app_state (key TEXT PRIMARY KEY, value TEXT)")


def get_current_task(db: sqlite3.Connection) -> str | None:
    row = db.execute("SELECT value FROM app_state WHERE key = 'current_task'").fetchone()
    return row[0] if row else None


def set_current_task(db: sqlite3.Connection, task: str | None) -> None:
    # A missing key is the unset state. Never save the literal string 'None'.
    if task is None:
        db.execute("DELETE FROM app_state WHERE key = 'current_task'")
    else:
        db.execute(
            "INSERT INTO app_state (key, value) VALUES ('current_task', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (task,),
        )
