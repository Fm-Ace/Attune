"""Inspect the exported Attune activity CSV without changing it."""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "activities.csv"
COLUMNS = {"id", "app", "title", "task_context", "idle", "start_time", "end_time", "duration_seconds"}


def record_id(value: str) -> int | None:
    """Accept positive IDs written with ordinary decimal digits."""
    if not value.isascii() or not value.isdecimal():
        return None
    try:
        number = int(value)
    except ValueError:  # A malformed ID can exceed Python's integer parsing limit
        return None
    return number if number > 0 else None


def valid_duration(row: dict[str, str]) -> float | None:
    """Return seconds only when the duration agrees with both timestamps."""
    values = [row[field] for field in ("start_time", "end_time", "duration_seconds")]
    if any("_" in value for value in values):  # Reject Python digit separators in exported numbers
        return None
    try:
        start, end, duration = map(float, values)
    except ValueError:
        return None
    if not all(map(math.isfinite, (start, end, duration))) or end < start or duration < 0:
        return None
    elapsed = end - start
    if not math.isfinite(elapsed):
        return None
    # Allow rounding noise when elapsed time is close to zero
    if not math.isclose(duration, elapsed, rel_tol=1e-9, abs_tol=1e-9):
        return None
    return duration


def inspect_data(source: Path) -> None:
    """Summarize activity quality without printing titles or task descriptions."""
    total = duplicates = malformed = 0
    missing = dict.fromkeys(("app", "title", "task_context"), 0)
    idle = Counter()
    apps = Counter()
    durations = []
    seen_ids = set()

    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        if len(header) != len(COLUMNS) or set(header) != COLUMNS:
            raise ValueError("expected the eight exported activity column names, each once")

        for fields in reader:
            total += 1
            wrong_width = len(fields) != len(header)
            malformed += wrong_width
            row = dict(zip(header, (value.strip() for value in fields), strict=False))
            for field in missing:  # Include invalid rows in the data quality counts
                missing[field] += not row.get(field)

            identifier = record_id(row.get("id", ""))
            if identifier is None:
                continue
            if identifier in seen_ids:
                duplicates += 1
                continue
            seen_ids.add(identifier)  # The first occurrence owns the ID even if the row is invalid

            if wrong_width or not row["app"] or not row["title"]:
                continue
            duration = valid_duration(row)
            if duration is None or row["idle"] not in ("0", "1"):
                continue

            durations.append(duration)  # Only valid rows contribute to the distributions
            idle[row["idle"]] += 1
            app = row["app"]
            if "/" in app or "\\" in app or app.casefold().startswith("www."):
                app = "[redacted URL or path]"  # A malformed app field can contain a URL or path
            apps[app] += 1

    print("Attune inspection: exported CSV records only (not the entire activity database).")
    print(f"Total exported records: {total}")
    print(f"Valid records: {len(durations)}")
    print(f"Invalid records: {total - len(durations)} ({malformed} with the wrong number of fields)")
    print(f"Duplicate record IDs (occurrences after the first): {duplicates}")
    print(f"Missing application names: {missing['app']}")
    print(f"Missing window titles: {missing['title']}")
    print(f"Missing task context: {missing['task_context']}")
    print(f"Idle records (valid only): {idle['1']}")
    print(f"Non-idle records (valid only): {idle['0']}")
    if durations:
        median = statistics.median(durations)
        if not math.isfinite(median):
            # Halve the inputs before averaging to keep very large middle values finite
            median = statistics.median(value / 2 for value in durations) * 2
        print("Duration statistics in seconds (valid records):")
        print(f"  Minimum: {min(durations):.6g}")
        print(f"  Median: {median:.6g}")
        print(f"  Average: {statistics.mean(durations):.6g}")
        print(f"  Maximum: {max(durations):.6g}")
    else:
        print("Duration statistics: unavailable (no valid records).")

    print("Most frequently recorded applications (up to 10, valid records):")
    if not apps:
        print("  None")
    for app, count in sorted(apps.items(), key=lambda item: (-item[1], item[0]))[:10]:
        print(f"  {json.dumps(app)}: {count}")  # Escape control characters in untrusted app labels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="summarize the exported activity CSV")
    inspect.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV file to inspect")
    args = parser.parse_args(argv)

    try:
        inspect_data(args.input)
    except FileNotFoundError:
        print(
            "Inspection failed: input CSV not found. Run the exporter or specify --input.",
            file=sys.stderr,
        )
        return 1
    except UnicodeError:
        print("Inspection failed: input CSV must be UTF-8.", file=sys.stderr)
        return 1
    except csv.Error:
        print("Inspection failed: malformed CSV (check quoting and field sizes).", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"Inspection failed: {error}.", file=sys.stderr)
        return 1
    except OSError:
        print("Inspection failed: could not read the input CSV.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
