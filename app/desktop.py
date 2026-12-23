"""Run the bundled React interface inside Windows WebView2"""

import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import run_attune
from app import focus
from ml.reviews import LABELS, Reviews
from tracking.database import DB_PATH

RESIZE_EDGES = ("w", "e", "n", "nw", "ne", "s", "sw", "se")


class Desktop:
    """Expose these methods to React through window.pywebview.api"""

    def set_window_icon(self, dark):
        # WebView2 initializes the .NET runtime before the first bridge call.
        from System import Action
        from System.Drawing import Icon

        form = self._window.native
        theme = "dark" if dark else "light"

        def apply():
            if theme not in self._icons:
                path = Path(__file__).parent / "ui" / "icons" / f"pinwheel-{theme}.ico"
                self._icons[theme] = Icon(str(path))
            form.Icon = self._icons[theme]

        # Only the Windows UI thread can update the icon
        form.Invoke(Action(apply))

    def window_action(self, action):
        window = self._window
        if action == "close":
            window.destroy()
        elif action == "minimize":
            window.minimize()
        elif action == "maximize":
            if str(window.native.WindowState) == "Maximized":
                window.restore()
            else:
                window.maximize()
        elif action in RESIZE_EDGES:
            # Win32 WMSZ values start at one in this order.
            import win32con
            import win32gui

            edge = RESIZE_EDGES.index(action) + 1
            win32gui.PostMessage(
                window.native.Handle.ToInt64(), win32con.WM_SYSCOMMAND, win32con.SC_SIZE + edge, 0
            )
        return str(window.native.WindowState) == "Maximized" if action == "maximize" else None

    def status(self):
        xp, session, task = focus.progress()
        with closing(sqlite3.connect(DB_PATH)) as db:
            recent = db.execute(
                "SELECT task, minutes FROM focus_sessions WHERE confirmed = 1 ORDER BY id DESC LIMIT 6"
            ).fetchall()
        return dict(
            xp=xp,
            session=asdict(session) if session else None,
            task=task,
            recent=recent,
            tracking=run_attune.is_running(),
            durations=focus.DURATIONS,
        )

    def start(self, task, minutes):
        focus.start(task, minutes)
        return self.status()

    def finish(self, session_id, confirm):
        focus.finish(session_id, confirm=confirm)
        return self.status()

    def tracking(self):
        return run_attune.is_running()

    def toggle(self, enable):
        if enable:
            if not self.tracking() and run_attune.main(start_only=True):
                raise RuntimeError("Could not change tracking. Check attune.startup.log.")
        else:
            run_attune.request_stop()
            # Give the tracker time to finish writing the last row
            for _ in range(20):
                if not self.tracking():
                    break
                time.sleep(0.1)
        return self.status()

    def activities(self):
        with closing(sqlite3.connect(DB_PATH)) as db:
            # Let us read columns by name instead of position
            db.row_factory = sqlite3.Row
            rows = db.execute("""SELECT id, app, title, task_context, start_time
                                 FROM activity_log ORDER BY id DESC LIMIT 40""").fetchall()
            predicted = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='activity_predictions'"
            ).fetchone()
        labels = {row["id"]: row for row in Reviews(DB_PATH).recent(40)} if predicted else {}
        return [dict(row, prediction=labels.get(row["id"])) for row in rows]

    def review(self, activity_id, label):
        if label not in LABELS:
            raise ValueError("Choose an activity label.")
        Reviews(DB_PATH).save(activity_id, label)
        return self.activities()


def main():
    import webview

    assets = Path(__file__).parent / "ui"
    html = (assets / "index.html").read_text(encoding="utf8")
    script = (assets / "dist/app.js").read_text(encoding="utf8")
    desktop = Desktop()
    # js_api lets the buttons call public methods on Desktop
    desktop._window = webview.create_window(
        "Attune",
        html=html.replace("/* bundle */", script),
        js_api=desktop,
        frameless=True,
        easy_drag=False,
        width=1070,
        height=760,
        min_size=(820, 650),
        background_color="#f6f6f7",
    )
    desktop._icons = {}
    try:
        webview.start(gui="edgechromium")
    finally:
        for icon in desktop._icons.values():
            icon.Dispose()
