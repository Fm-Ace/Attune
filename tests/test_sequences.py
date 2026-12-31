"""Audit the sequence benchmark independently of model training."""

import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ml.pipeline import sequences


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = sequences.load()

    def test_paired_contrasts(self):
        for role, count in (("train", 26), ("dev", 8), ("test", 18)):
            groups = defaultdict(list)
            for row in self.splits[role]:
                groups[row["group"]].append(row)
            self.assertEqual(len(groups), count)
            for group, rows in groups.items():
                tasks = defaultdict(Counter)
                histories = defaultdict(list)
                switches = defaultdict(list)
                for row in rows:
                    label = row["expected"]
                    tasks[row["task"]][label] += 1
                    window = row["app"], row["title"]
                    histories[row["task"], window].append(label)
                    switches[window, row["prev_app"], row["prev_title"]].append(label)
                self.assertEqual(len(tasks), 2, group)
                for counts in tasks.values():
                    self.assertEqual(counts, Counter(useful=2, distracting=2, review=1, neutral=1))
                self.assertEqual(
                    sum(sorted(v) == ["distracting", "review", "useful"] for v in histories.values()),
                    2, group,
                )
                self.assertEqual(
                    sum(sorted(v) == ["distracting", "useful"] for v in switches.values()),
                    4, group,
                )

    def test_invalid_sequences(self):
        sample = {role: rows[:1] for role, rows in self.splits.items()}
        sequences.validate(sample, {})
        train, dev = sample["train"][0], sample["dev"][0]
        for field in ("task", "title", "group", "prev_title"):
            bad = dict(dev, **{field: "  " + train[field].upper()})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Overlapping"):
                sequences.validate(dict(sample, dev=[bad]), {})
        for changes in ({"expected": "other"}, {"prev_app": " "}, {"prev_title": None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                sequences.validate(dict(sample, dev=[dict(dev, **changes)]), {})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            sequences.validate(dict(sample, train=[train, dict(train, expected="neutral")]), {})
        old = dict(train, task="different", group="archive", title=dev["prev_title"] + " - Brave")
        with self.assertRaisesRegex(ValueError, "Overlapping title"):
            sequences.validate(sample, {"archive": [old]})

    def test_seal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for role in self.splits:
                path = sequences.ROOT / f"{role}.csv"
                (root / path.name).write_bytes(path.read_bytes())
            with (root / "test.csv").open("a", encoding="utf-8") as file:
                file.write("changed")
            with patch.object(sequences, "ROOT", root), self.assertRaisesRegex(ValueError, "Sealed"):
                sequences.load()
