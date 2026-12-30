"""Audit the research splits without loading the classifier or private activity."""

import hashlib
import json
import unittest
from collections import Counter, defaultdict

from ml.pipeline import data


class PipelineDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = data.load()

    def test_roles_cover_the_legacy_corpus_once(self):
        summary = data.validate(self.splits)
        json.dumps(summary, allow_nan=False)
        legacy = [source for sources in data.LEGACY.values() for source in sources]
        self.assertCountEqual(legacy, [p.stem for p in data.ROOT.glob("*.csv")] + ["contrasts13"])
        self.assertEqual(summary["regression"]["rows"], 1742)
        self.assertEqual(summary["calibration"]["sources"]["windows_fit"], 288)
        self.assertEqual(summary["train"]["sources"]["contrasts13"], 4000)
        self.assertTrue(
            all(r["weight"] == 0.25 for r in self.splits["train"] if r["source"] == "contrasts13")
        )

    def test_scenarios_pair_goals_without_changing_the_window(self):
        for role, count in (("train", 20), ("dev", 8), ("calibration", 8), ("test", 12)):
            groups = defaultdict(list)
            for row in self.splits[role]:
                if row["source"] == f"contextual_{role}":
                    groups[row["group"]].append(row)
            self.assertEqual(len(groups), count)
            for group, rows in groups.items():
                tasks = defaultdict(Counter)
                windows = defaultdict(list)
                for row in rows:
                    tasks[row["task"]][row["expected"]] += 1
                    windows[row["app"], row["title"]].append(row["expected"])
                self.assertEqual(len(tasks), 2, group)
                for labels in tasks.values():
                    self.assertEqual(labels, Counter(useful=2, distracting=2, neutral=1, review=1), group)
                self.assertEqual(
                    Counter(tuple(sorted(pair)) for pair in windows.values()),
                    {("distracting", "useful"): 4, ("neutral", "neutral"): 1, ("review", "review"): 1},
                    group,
                )

    def test_invalid_splits_fail_closed(self):
        # Reuse tiny slices so failures can't accidentally come from unrelated rows.
        splits = {role: rows[:1] for role, rows in self.splits.items()}
        data.validate(splits)
        for field in ("group", "task", "title", "source", "expected"):
            value = "  " + splits["train"][0][field].upper()
            bad_row = {**splits["dev"][0], field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                data.validate({**splits, "dev": [bad_row]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            data.validate({**splits, "train": splits["train"] * 2})

    def test_locked_scenarios(self):
        # Ignore Windows line ending conversions. Future challenges need a new version.
        text = (data.ROOT / "contextual/test.csv").read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256(text.encode()).hexdigest(),
            "d7550ceb3677d9af96ea5365cd7d7201c440737d8881a698fd5ca780d4288aa2",
        )
