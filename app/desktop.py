"""Run the bundled React interface inside Windows WebView2"""

import sqlite3
import time
from contextlib import closing
from pathlib import Path

import run_attune
from ml.reviews import LABELS, Reviews
from tracking.database import DB_PATH, task_database
from tracking.insights import summarize
from tracking.task_state import set_current_task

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
            form.ShowIcon = True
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

    def accent(self, color):
        if color not in ("mono", "lime", "orange", "sky", "violet"):
            raise ValueError("Unknown accent")
        with task_database() as db:
            db.execute("INSERT OR REPLACE INTO app_state(key,value) VALUES ('accent',?)", (color,))

    def theme(self, dark):
        with task_database() as db:
            db.execute(
                "INSERT OR REPLACE INTO app_state(key,value) VALUES ('theme',?)",
                ("dark" if dark else "light",),
            )

    def welcome_done(self):
        with task_database() as db:
            db.execute("INSERT OR REPLACE INTO app_state(key,value) VALUES ('welcomed','yes')")

    def goal(self, value):
        with task_database() as db:
            set_current_task(db, value.strip() or None)
        return self.status()

    def overview(self):
        with closing(sqlite3.connect(DB_PATH)) as db:
            days = summarize(db)
            settings = dict(db.execute("SELECT key,value FROM app_state"))
        running = self.tracking()
        return dict(
            days=days,
            rows=self.activities(),
            running=running,
            task=settings.get("current_task", ""),
            welcomed=settings.get("welcomed") == "yes",
            model=settings.get("model_status", "Off") if running else "Off",
            labels_failed=settings.get("model_status") == "Unavailable",
        )

    def status(self):
        with task_database() as db:
            settings = dict(db.execute("SELECT key,value FROM app_state"))
        return dict(
            dark=settings.get("theme") != "light",
            accent=settings.get("accent", "mono"),
        )

    def tracking(self):
        return run_attune.is_running()

    def toggle(self, enable, predictions=True):
        if enable:
            if self.tracking():
                return self.status()
            with task_database() as db:
                db.execute(
                    "INSERT OR REPLACE INTO app_state(key,value) VALUES ('model_status',?)",
                    ("Loading" if predictions else "Off",),
                )
            if run_attune.main(start_only=True, predictions=bool(predictions)):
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
            rows = db.execute("""SELECT id, app, title, task_context, start_time, idle, COALESCE(end_time,last_seen)-start_time AS seconds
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
        width=1180,
        height=800,
        min_size=(820, 650),
        background_color="#000000",
    )
    desktop._icons = {}
    try:
        webview.start(gui="edgechromium")
    finally:
        for icon in desktop._icons.values():
            icon.Dispose()
