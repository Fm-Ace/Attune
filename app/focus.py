"""Manage timed sessions and count confirmed minutes as XP"""

import time
from dataclasses import dataclass

from tracking.database import task_database
from tracking.task_state import get_current_task, set_current_task

DURATIONS = (5, 15, 25, 50)


@dataclass(frozen=True)
class Session:
    id: int
    task: str
    minutes: int
    deadline: float


def progress():
    with task_database() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS focus_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT NOT NULL,
            minutes INTEGER NOT NULL, deadline REAL NOT NULL, confirmed INTEGER NOT NULL DEFAULT 0
        )""")
        # Only one row can be waiting for confirmation at a time
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_active_focus
                      ON focus_sessions(confirmed) WHERE confirmed = 0""")
        xp = db.execute(
            "SELECT COALESCE(SUM(minutes), 0) FROM focus_sessions WHERE confirmed = 1"
        ).fetchone()[0]
        row = db.execute(
            "SELECT id, task, minutes, deadline FROM focus_sessions WHERE confirmed = 0"
        ).fetchone()
        return xp, Session(*row) if row else None, get_current_task(db)


def start(task, minutes):
    task = task.strip()
    if not task or minutes not in DURATIONS:
        raise ValueError("Enter a task and choose a session length.")
    with task_database() as db:
        if db.execute("SELECT 1 FROM focus_sessions WHERE confirmed = 0").fetchone():
            raise ValueError("A session is already open. Finish or discard it first.")
        db.execute(
            "INSERT INTO focus_sessions(task, minutes, deadline) VALUES (?, ?, ?)",
            (task, minutes, time.time() + minutes * 60),
        )
        set_current_task(db, task)


def finish(session_id, *, confirm):
    with task_database() as db:
        row = db.execute(
            "SELECT task, deadline FROM focus_sessions WHERE id = ? AND confirmed = 0", (session_id,)
        ).fetchone()
        if row is None:
            raise ValueError("This session has already ended.")
        if confirm:
            if time.time() < row[1]:
                raise ValueError("The timer is still running.")
            db.execute("UPDATE focus_sessions SET confirmed = 1 WHERE id = ?", (session_id,))
        else:
            db.execute("DELETE FROM focus_sessions WHERE id = ?", (session_id,))
        if get_current_task(db) == row[0]:
            set_current_task(db, None)
