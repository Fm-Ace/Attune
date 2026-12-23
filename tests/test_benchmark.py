"""Check benchmark reproducibility without downloading the encoder"""

import importlib.util
import unittest

has_numerics = importlib.util.find_spec("numpy") and importlib.util.find_spec("threadpoolctl")


@unittest.skipUnless(has_numerics, "Install the numerical ML dependencies")
class BenchmarkTests(unittest.TestCase):
    def test_candidate_splits_are_disjoint(self):
        from ml.research.final13 import contrasts
        from ml.research.selection import DEV, TEST, V13_FIT, check_splits, datasets, read

        pairs = list(contrasts())
        self.assertEqual(len(pairs), 4000)
        self.assertEqual(len({(r["task"], r["title"]) for r in pairs}), 4000)
        for label in ("useful", "distracting"):
            self.assertEqual(sum(r["expected"] == label for r in pairs), 2000)
        checks = (
            *TEST,
            "fresh",
            "switchback",
            "nearby",
            "field10",
            "recheck",
            "check11",
            "blind12",
            "blind13",
            "blind13b",
        )
        groups = [
            datasets(V13_FIT) + pairs,
            read("windows_fit"),
            datasets(DEV),
            *(read(n) for n in checks),
        ]
        check_splits(groups)
        with self.assertRaisesRegex(ValueError, "Overlapping task"):
            check_splits([groups[0], groups[0]])

    def test_training_and_eval_examples_have_consistent_targets_and_task_switches(self):
        from collections import defaultdict

        from ml.research.experiment import read

        sizes = {
            "contrasts_v7": 288,
            "fresh": 150,
            "variety": 1056,
            "switchback": 160,
            "intent": 900,
            "nearby": 66,
            "public": 304,
            "field10": 100,
            "recheck": 60,
            "practical": 236,
            "check11": 60,
            "diverse": 5000,
            "blind12": 300,
            "context13": 160,
            "blind13": 160,
        }
        for name, size in sizes.items():
            rows = read(name)
            self.assertEqual(len({(r["task"], r["title"]) for r in rows}), size)
            self.assertEqual(len(rows), size)
            labels = defaultdict(set)
            for row in rows:
                labels[row["title"]].add(row["expected"])
            self.assertTrue(any(group == {"useful", "distracting"} for group in labels.values()))

    def test_final_holdout_is_balanced_per_task(self):
        from collections import Counter, defaultdict

        from ml.research.experiment import read

        rows = read("blind13b")
        self.assertEqual(len({r["title"] for r in rows}), 120)
        tasks = defaultdict(Counter)
        for row in rows:
            tasks[row["task"]][row["expected"]] += 1
        self.assertEqual(len(tasks), 30)
        for counts in tasks.values():
            self.assertEqual(counts, Counter(useful=2, distracting=2))

    def test_v8_tasks_have_balanced_labels_and_switches(self):
        from collections import Counter, defaultdict

        from ml.research.experiment import read

        for name, count in (("variety", 264), ("switchback", 32)):
            tasks = defaultdict(Counter)
            titles = defaultdict(set)
            for row in read(name):
                tasks[row["task"]][row["expected"]] += 1
                titles[row["title"]].add(row["expected"])
            self.assertEqual(len(tasks), count)
            expected = Counter(useful=2, distracting=2, neutral=int(name == "switchback"))
            for labels in tasks.values():
                self.assertEqual(labels, expected)
            if name == "switchback":
                switches = sum(labels == {"useful", "distracting"} for labels in titles.values())
                self.assertGreaterEqual(switches, 16)

    def test_v12_training_mix_and_independent_tasks(self):
        from collections import Counter, defaultdict

        from ml.research.experiment import read

        rows = read("diverse")
        self.assertEqual(
            Counter(r["category"] for r in rows),
            {
                "programming": 600,
                "school": 600,
                "office": 600,
                "entertainment": 500,
                "research": 500,
                "personal": 500,
                "distractions": 800,
                "ambiguous": 500,
                "switching": 400,
            },
        )
        titles = defaultdict(list)
        for row in rows:
            titles[row["title"]].append(row["expected"])
        self.assertEqual(len(titles), 2500)
        for pair in titles.values():
            self.assertCountEqual(pair, ["useful", "distracting"])
        for name, count in (("diverse", 1250), ("blind12", 60), ("context13", 40), ("blind13", 40)):
            tasks = defaultdict(Counter)
            for row in read(name):
                tasks[row["task"]][row["expected"]] += 1
            self.assertEqual(len(tasks), count)
            for labels in tasks.values():
                self.assertEqual(
                    labels, Counter(useful=2, distracting=2, neutral=int(name == "blind12"))
                )

    def test_public_sources_and_paired_labels(self):
        from collections import defaultdict

        from ml.research.experiment import read

        for name, count in (("public", 152), ("field10", 26), ("practical", 118)):
            rows = read(name)
            sources = {r["source"] for r in rows if r["source"]}
            self.assertEqual(len(sources), count)
            self.assertTrue(
                all(
                    s.startswith(
                        ("https://www.gov.uk/", "https://docs.python.org/", "https://git-scm.com/")
                    )
                    for s in sources
                )
            )
            for key in ("task", "title"):
                labels = defaultdict(list)
                for row in rows:
                    labels[row[key]].append(row["expected"])
                for pair in labels.values():
                    self.assertCountEqual(pair, ["useful", "distracting"])

    def test_v11_reuses_v10_encoder_but_has_a_distinct_cache_key(self):
        import numpy as np

        from ml.classifier import BLOCK, HEAD, PAIR_HEAD, PAIR_V13, V10, V11, V12, encoder_files

        self.assertEqual(encoder_files(V11), encoder_files(V10) + (PAIR_HEAD,))
        self.assertEqual(encoder_files(V12), encoder_files(V10) + (BLOCK,))
        self.assertEqual(encoder_files(HEAD), encoder_files(V12) + (PAIR_V13,))
        weights = np.load(PAIR_HEAD, allow_pickle=False)
        self.assertEqual(weights.shape, (385,))
        self.assertTrue(np.isfinite(weights).all())

    def test_weighted_ridge_matches_repeated_examples(self):
        import numpy as np

        from ml.research.selection import fit_scaled

        x = np.array([[1.0, 0.0, 1.0, 0.7, 1.0], [0.0, 1.0, 1.0, 0.3, 1.0]])
        y = np.array([1.0, -1.0])
        weighted = fit_scaled(x, y, sample_weight=[1, 2])
        repeated = fit_scaled(x[[0, 1, 1]], y[[0, 1, 1]])
        np.testing.assert_allclose(weighted, repeated, atol=1e-10)

    def test_replacing_layer_invalidates_cached_features(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock, patch

        import numpy as np

        from ml.research import benchmark

        with tempfile.TemporaryDirectory() as folder:
            head = Path(folder) / "model.npy"
            encoder = Mock()
            encoder.vector.return_value = np.ones(3)
            with (
                patch.object(benchmark, "CACHE", Path(folder)),
                patch.object(benchmark, "HEAD", head),
                patch.object(benchmark, "load_classifier", return_value=encoder),
                patch.object(benchmark, "read", return_value=[{"task": "task", "title": "title"}]),
            ):
                for contents in (b"one", b"one", b"two"):
                    head.with_suffix(".safetensors").write_bytes(contents)
                    list(benchmark.matrices(["sample"]))
                self.assertEqual(encoder.vector.call_count, 2)

    def test_repeated_seeds_and_disjoint_groups(self):
        import numpy as np

        from ml.research.benchmark import sample, scored
        from ml.research.experiment import read

        rows = read("windows_fit")
        rows, _ = scored(rows, np.zeros((len(rows), 3)), np.zeros(3))
        for seed in range(20):
            fit, cal = sample(rows, seed, 24, 12)
            self.assertEqual(len(set(fit)), 24)
            self.assertEqual(len(set(cal)), 12)
            for field in ("title", "task"):
                self.assertTrue({rows[i][field] for i in fit}.isdisjoint(rows[j][field] for j in cal))
            repeat = sample(rows, seed, 24, 12)
            np.testing.assert_array_equal(fit, repeat[0])
            np.testing.assert_array_equal(cal, repeat[1])
        with self.assertRaises(ValueError):
            sample(rows, 0, 999, 12)

    def test_full_history_preserves_the_previous_fit(self):
        import numpy as np

        from ml.confidence import fit_confidence
        from ml.fitting import adjust, calibrate_local

        rng = np.random.default_rng(2)
        x = rng.normal(size=(150, 8))
        base = np.ones(8)
        labels = x[:, 0] > 0
        target = np.where(labels, 1.0, -1.0)
        old = base + x.T @ np.linalg.solve(x @ x.T + 10 * np.eye(len(x)), target - x @ base)
        np.testing.assert_allclose(adjust(base, x, labels), old)
        np.testing.assert_allclose(calibrate_local(x[:, 0], labels), fit_confidence(x[:, 0], labels))

    def test_small_fit_limits_drift(self):
        import numpy as np

        from ml.confidence import CONFIDENCE_WEIGHTS, fit_confidence
        from ml.fitting import adjust, calibrate_local

        rng = np.random.default_rng(23)
        x = rng.normal(size=(24, 6))
        labels = x[:, 0] > 0
        base = np.zeros(6)
        self.assertLess(
            np.linalg.norm(adjust(base, x, labels)), np.linalg.norm(adjust(base, x, labels, penalty=10))
        )
        m = x[:12, 0]
        correct = np.ones(12)
        self.assertLess(
            np.linalg.norm(calibrate_local(m, correct) - CONFIDENCE_WEIGHTS),
            np.linalg.norm(fit_confidence(m, correct) - CONFIDENCE_WEIGHTS),
        )

    def test_both_tracker_and_export_system_app_names_use_neutral_rules(self):
        from ml.classifier import label

        for name in ("Taskmgr.exe", "Taskmgr", "taskmgr.EXE"):
            self.assertEqual(label(name, "Processes", 0.2), "neutral")

    def test_challenger_does_not_learn_from_its_checks(self):
        from ml.research.challenger import CHECKS, training_rows
        from ml.research.experiment import read

        original, extra = training_rows()
        self.assertEqual(len(extra), 480)
        self.assertEqual(len({(r["task"], r["title"]) for r in extra}), len(extra))
        learned = original + extra + read("windows_fit")
        for name in CHECKS:
            for field in ("task", "title"):
                with self.subTest(dataset=name, field=field):
                    # Navigation labels use fixed rules and may share generic titles.
                    known = {r[field].casefold() for r in learned if r["expected"] != "neutral"}
                    held_out = {r[field].casefold() for r in read(name) if r["expected"] != "neutral"}
                    self.assertTrue(known.isdisjoint(held_out), known & held_out)

    def test_home_is_a_navigation_label_only_on_its_own(self):
        from ml.classifier import label

        self.assertEqual(label("explorer", "Home - File Explorer", 0.1), "neutral")
        self.assertEqual(label("chrome", "Home lab desk tour", 0.1), "distracting")
        self.assertEqual(label("chrome", "Home fixtures - TeamSnap", 0.9), "useful")

    def test_navigation_words_in_content_do_not_hide_a_prediction(self):
        from ml.classifier import label

        for title in ("Desktop publishing", "Loading data in pandas", "Build a password manager"):
            self.assertEqual(label("Chrome", title, 0.8), "useful")
        for title in ("Loading...", "New Tab – Chrome", "Untitled window", "Sign in - GitHub"):
            self.assertEqual(label("Chrome", title, 0.8), "neutral")

    def test_sessions_exclude_training_tasks_and_titles(self):
        from ml.research.challenger import training_rows
        from ml.research.experiment import read

        original, extra = training_rows()
        learned = original + extra
        for name in ("selection", "windows_fit", "release", "field_check"):
            learned.extend(read(name))
        for field in ("task", "title"):
            known = {row[field].casefold() for row in learned}
            fresh = {row[field].casefold() for row in read("sessions") if row["expected"] != "neutral"}
            self.assertFalse(known & fresh)

    def test_release_tasks_and_titles_are_unseen(self):
        from ml.research.challenger import training_rows
        from ml.research.experiment import read

        original, extra = training_rows()
        learned = original + extra + read("selection") + read("windows_fit")
        for field in ("task", "title"):
            known = {row[field].casefold() for row in learned}
            fresh = {row[field].casefold() for row in read("release") if row["expected"] != "neutral"}
            self.assertFalse(known & fresh)

    def test_candidate_is_separate_and_loads_without_pickle(self):
        import numpy as np

        from ml.classifier import HEAD
        from ml.research.challenger import CANDIDATE

        live = np.load(HEAD, allow_pickle=False)
        with np.load(CANDIDATE, allow_pickle=False) as candidate:
            self.assertEqual(len(candidate["weights"]) + 1, len(live))
            self.assertFalse(np.array_equal(candidate["weights"], np.delete(live, -3)))
            self.assertEqual(candidate["confidence"].shape, (3,))
            for values in candidate.values():
                self.assertTrue(np.isfinite(values).all())
