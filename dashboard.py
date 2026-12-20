"""Run the bundled React interface inside Windows WebView2."""
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import focus
import run_attune
from reviews import LABELS, Reviews
from set_task import DB_PATH


class Desktop:
    def status(self):
        xp, session, task = focus.progress()
        with closing(sqlite3.connect(DB_PATH)) as db:
            recent = db.execute(
                "SELECT task, minutes FROM focus_sessions WHERE confirmed = 1 ORDER BY id DESC LIMIT 6"
            ).fetchall()
        return dict(xp=xp, session=asdict(session) if session else None, task=task,
                    recent=recent, tracking=run_attune.is_running(), durations=focus.DURATIONS)

    def start(self, task, minutes):
        focus.start(task, minutes)
        return self.status()

    def finish(self, session_id, confirm):
        focus.finish(session_id, confirm=confirm)
        return self.status()

    def tracking(self):
        return run_attune.is_running()

    def toggle(self, enable):
        if not enable:
            run_attune.request_stop()
        elif not self.tracking() and run_attune.main(start_only=True):
            raise RuntimeError("Could not change tracking. Check attune.startup.log.")
        if not enable:
            for _ in range(20):
                if not self.tracking():
                    break
                time.sleep(0.1)
        return self.status()

    def activities(self):
        with closing(sqlite3.connect(DB_PATH)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""SELECT id, app, title, task_context, start_time
                                 FROM activity_log ORDER BY id DESC LIMIT 40""").fetchall()
            predicted = db.execute("SELECT 1 FROM sqlite_master WHERE name='activity_predictions'").fetchone()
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
    webview.create_window("Attune", html=html.replace("/* bundle */", (assets / "dist/app.js").read_text(
        encoding="utf8")), js_api=Desktop(), width=1070, height=760, min_size=(820, 650),
        background_color="#10161d")
    webview.start(gui="edgechromium")


if __name__ == "__main__":
    if sys.argv[1:] == ["--tracker"]:
        import attune
        sys.exit(attune.main())
    main()
