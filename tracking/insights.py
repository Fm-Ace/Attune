"""Split active window time across local days for the dashboard"""

from collections import defaultdict
from datetime import datetime, time, timedelta


def active_windows(db, since):
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    label = "NULL"
    joins = ""
    if "activity_predictions" in tables:
        joins = "LEFT JOIN activity_predictions p ON p.activity_id = a.id"
        label = "p.label"
        if {"prediction_details", "activity_reviews", "review_samples"} <= tables:
            # Hide predictions until the blind review is complete
            joins += """
                LEFT JOIN prediction_details d ON d.activity_id = a.id
                LEFT JOIN activity_reviews r ON r.id = (
                    SELECT MAX(id) FROM activity_reviews WHERE activity_id = a.id
                )
                LEFT JOIN (
                    SELECT DISTINCT app,title,task_context FROM activity_log
                    JOIN review_samples ON activity_id=id WHERE status='pending'
                ) hidden USING(app,title,task_context)
            """
            label = "CASE WHEN hidden.app IS NULL THEN COALESCE(r.label,d.personal_label,p.label) END"
    return db.execute(
        f"""
        SELECT a.start_time, COALESCE(a.end_time,a.last_seen), a.app, a.task_context, {label}
        FROM activity_log a {joins}
        WHERE a.idle=0 AND COALESCE(a.end_time,a.last_seen)>?
        ORDER BY a.start_time
    """,
        (since,),
    )


def summarize(db, now=None):
    now = now or datetime.now()
    today = now.date()
    first = today - timedelta(days=13)
    dates = [first + timedelta(days=i) for i in range(15)]
    # Local midnights handle daylight saving changes
    edges = [datetime.combine(day, time.min).timestamp() for day in dates]
    days = [
        dict(
            date=day.isoformat(),
            useful=0,
            neutral=0,
            distracting=0,
            unknown=0,
            apps=defaultdict(float),
            goals=defaultdict(float),
        )
        for day in dates[:-1]
    ]
    index = 0
    for start, end, app, task, label in active_windows(db, edges[0]):
        start = max(start, edges[0])
        end = min(end, now.timestamp())
        while index < 13 and start >= edges[index + 1]:
            index += 1
        day_index = index
        while start < end and day_index < 14:
            day = days[day_index]
            stop = min(end, edges[day_index + 1])
            seconds = stop - start
            day[label or "unknown"] += seconds
            day["apps"][app] += seconds
            day["goals"][task or "No goal"] += seconds
            start = stop
            day_index += 1
    return days
