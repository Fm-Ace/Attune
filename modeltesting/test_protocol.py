"""Check splits without invoking a model, downloading weights or reading user logs."""

import unittest
from collections import Counter
from itertools import combinations

from ml.classifier import label
from modeltesting.bench import examples


class ProtocolTests(unittest.TestCase):
    def test_splits(self):
        sets = {
            name: examples(name)
            for name in ["windows_fit", "switches", "selection", "windows_test", "blind", "fresh"]
        }
        for a, b in combinations(sets, 2):
            for field in ("task", "title"):
                with self.subTest(left=a, right=b, field=field):
                    left = {r[field].strip().casefold() for r in sets[a]}
                    right = {r[field].strip().casefold() for r in sets[b]}
                    self.assertFalse(left & right)
        fresh = sets["fresh"]
        self.assertEqual(len({r["task"] for r in fresh}), 36)
        self.assertEqual(Counter(r["expected"] for r in fresh), {"useful": 108, "distracting": 108})
        self.assertEqual(len({(r["task"], r["title"]) for r in fresh}), 216)
        blind = sets["blind"]
        self.assertEqual(len({r["task"] for r in blind}), 32)
        self.assertEqual(Counter(r["expected"] for r in blind), {"useful": 96, "distracting": 96})
        self.assertEqual(len({(r["task"], r["title"]) for r in blind}), 192)

    def test_paired_interval(self):
        import numpy as np

        from modeltesting.compare import interval

        correct = np.ones(216)
        np.testing.assert_array_equal(interval(correct, correct), [0, 0])
        np.testing.assert_array_equal(interval(correct, 1 - correct), [1, 1])

    def test_navigation(self):
        # Browser and Explorer titles bypass the classifier in every candidate.
        for title in [
            "New Tab - Edge",
            "Sign in - Microsoft",
            "Open",
            "Save As",
            "Home - File Explorer",
            "Downloads - File Explorer",
            "about:blank",
            "Quick access",
            "Loading",
            "Search",
            "Print Preview",
            "Recycle Bin",
        ]:
            self.assertEqual(label("chrome", title, 0.8), "neutral")
        for row in examples("blind") + examples("fresh"):
            self.assertNotEqual(label("chrome", row["title"], 0.2), "neutral", row)

    def test_selection_keeps_a_joint_reader_and_filters_resource_overruns(self):
        from modeltesting.run import choose

        models = {"a": "cls", "b": "mean", "c": "e5", "slow": "pair", "d": "nli"}
        pins = dict.fromkeys(models, ("revision", "mit"))
        rows = [
            dict(model=name, accuracy=1 - i / 10, ece=0.1, mb=400, cpu=1, ms=50)
            for i, name in enumerate(models)
        ]
        rows[3]["ms"] = 501
        self.assertEqual(choose(models, pins, rows), ["a", "b", "c", "d"])
