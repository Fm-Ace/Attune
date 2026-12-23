"""Check prepare data behavior"""

import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ml import prepare_data

HEADER = ("id", "app", "title", "task_context", "idle", "start_time", "end_time", "duration_seconds")


class PrepareDataTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "synthetic.csv"

    def write_csv(self, rows, header=HEADER, path=None):
        with (path or self.source).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    def run_command(self, *args, script=None):
        if script is None:
            script = Path(prepare_data.__file__).resolve()
        return subprocess.run(
            [sys.executable, str(script), "inspect", *map(str, args)],
            cwd=self.root,
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )

    def test_report_is_read_only_and_does_not_disclose_activity_contents(self):
        self.write_csv(
            [
                (1, "Editor", "Private title,\nsecond line", "Private task text", 0, 1, 3, 2),
                (2, "Editor", "Another title", "", 1, 4, 8, 4),
                (3, "Browser", "Page title", " ", 0, 8, 20, 12),
            ]
        )
        before = self.source.read_bytes()
        result = self.run_command("--input", self.source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertNotIn("domain", result.stdout.lower())
        for line in (
            "exported CSV records only",
            "Total exported records: 3",
            "Valid records: 3",
            "Invalid records: 0",
            "Missing application names: 0",
            "Missing window titles: 0",
            "Missing task context: 2",
            "Idle records (valid only): 1",
            "Non-idle records (valid only): 2",
            "Minimum: 2",
            "Median: 4",
            "Average: 6",
            "Maximum: 12",
        ):
            self.assertIn(line, result.stdout)
        self.assertLess(result.stdout.index('"Editor": 2'), result.stdout.index('"Browser": 1'))
        for private in (
            "Private title",
            "second line",
            "Another title",
            "Page title",
            "Private task text",
        ):
            self.assertNotIn(private, result.stdout)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_invalid_and_duplicate_rows_are_counted_separately(self):
        self.write_csv(
            [
                (1, "Editor", "Title", "", 0, 1, 3, 2),
                ("001", "Duplicate app", "Title", "", 1, 1, 5, 4),
                (1, "Bad idle app", "Title", "", "true", 1, 3, 2),
                ("no", "Editor", "Title", "", 0, 1, 3, 2),
                (0, "Editor", "Title", "", 0, 1, 3, 2),
                (3, "Editor", "Title", "", 0, "NaN", 3, 2),
                (4, "Editor", "Title", "", 0, 1, "inf", 2),
                (5, "Editor", "Title", "", 0, 1, 3, "1e999"),
                (6, "Editor", "Title", "", 0, 1, 3, -2),
                (7, "Editor", "Title", "", 0, 3, 1, 2),
                (8, " ", "", "", 1, 1, 3, 2),
                (9, "Editor"),
                (10, "Editor", "Title", "", 0, 1, 3, 2, "extra"),
            ]
        )
        result = self.run_command("--input", self.source)
        self.assertEqual(result.returncode, 0, result.stderr)
        for line in (
            "Total exported records: 13",
            "Valid records: 1",
            "Invalid records: 12 (2 with the wrong number of fields)",
            "Duplicate record IDs (occurrences after the first): 2",
            "Missing application names: 1",
            "Missing window titles: 2",
            "Missing task context: 13",
            "Idle records (valid only): 0",
            "Non-idle records (valid only): 1",
            "Minimum: 2",
            "Median: 2",
            "Average: 2",
            "Maximum: 2",
            '"Editor": 1',
        ):
            self.assertIn(line, result.stdout)
        self.assertNotIn("Bad idle app", result.stdout)
        self.assertNotIn("Duplicate app", result.stdout)

    def test_invalid_first_occurrence_still_reserves_id(self):
        self.write_csv(
            [
                (1, "Editor", "Title", "", 2, 1, 3, 2),
                (1, "Editor", "Title", "", 0, 1, 3, 2),
            ]
        )
        result = self.run_command("--input", self.source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Valid records: 0", result.stdout)
        self.assertIn("Duplicate record IDs (occurrences after the first): 1", result.stdout)

    def test_duration_must_match_finite_elapsed_time(self):
        self.write_csv(
            [
                (1, "Rounded", "Title", "", 0, 0.1, 0.3, 0.2),
                (2, "Zero", "Title", "", 1, 10, 10, 0),
                (3, "Mismatch", "Title", "", 1, 1, 3, 3),
                (4, "Overflow", "Title", "", 0, -1e308, 1e308, 1e308),
            ]
        )
        result = self.run_command("--input", self.source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Valid records: 2", result.stdout)
        self.assertIn("Invalid records: 2", result.stdout)
        self.assertIn("Median: 0.1", result.stdout)
        self.assertNotIn("Mismatch", result.stdout)
        self.assertNotIn("Overflow", result.stdout)

    def test_median_of_large_finite_durations_stays_finite(self):
        self.write_csv(
            [
                (1, "Editor", "Title", "", 0, 0, 1e308, 1e308),
                (2, "Editor", "Title", "", 0, 0, 1.2e308, 1.2e308),
            ]
        )
        result = self.run_command("--input", self.source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Median: 1.1e+308", result.stdout)

    def test_default_path_is_relative_to_the_script_and_empty_export_is_valid(self):
        script = self.root / "project" / "ml" / "prepare_data.py"
        default_source = script.parent / "data" / "activities.csv"
        default_source.parent.mkdir(parents=True)
        shutil.copyfile(prepare_data.__file__, script)  # Keep the default-path check off the real export
        self.write_csv([], path=default_source)
        result = self.run_command(script=script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Total exported records: 0", result.stdout)
        self.assertIn("Duration statistics: unavailable", result.stdout)
        self.assertIn("  None", result.stdout)

    def test_missing_file_and_malformed_csv_fail_without_echoing_contents(self):
        result = self.run_command("--input", self.source)
        self.assertEqual(result.returncode, 1)
        self.assertIn("input CSV not found", result.stderr)
        self.assertFalse(self.source.exists())

        for contents, message in (
            (b"", "expected the eight exported activity column names"),
            (
                b"id,app,title,title,idle,start_time,end_time,duration_seconds\n",
                "expected the eight exported activity column names",
            ),
            ((",".join(HEADER) + '\n1,"secret broken quote\n').encode(), "malformed CSV"),
            (b"\xff", "must be UTF-8"),
        ):
            with self.subTest(message=message):
                self.source.write_bytes(contents)
                result = self.run_command("--input", self.source)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
                self.assertNotIn("secret", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_report_escapes_application_labels_and_redacts_urls(self):
        self.write_csv(
            [
                (1, "https://secret.example", "Title", "", 0, 1, 3, 2),
                (2, "Editor\nSynthetic", "Title", "", 0, 1, 3, 2),
            ]
        )
        result = self.run_command("--input", self.source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("secret.example", result.stdout)
        self.assertIn('"[redacted URL or path]": 1', result.stdout)
        self.assertIn(r'"Editor\nSynthetic": 1', result.stdout)


if __name__ == "__main__":
    unittest.main()
