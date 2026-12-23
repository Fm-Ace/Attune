"""Set, show, or clear the task that Attune records with new activities"""

import argparse
import sqlite3
import sys

from tracking.database import task_database
from tracking.task_state import get_current_task, set_current_task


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
