"""Regression checks for the offline pipeline without model downloads."""
import unittest

import numpy as np

from ml.pipeline import corpus, data, training
from ml.window_text import clean
from ml.pipeline.metrics import metrics, predictions
from ml.pipeline.routing import fit_gate, routed


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = corpus.corpus(640)

    def test_holdout_excluded_and_training_deterministic(self):
        self.assertNotIn("test", self.rows)
        rows = self.rows["train"]
        self.assertEqual(rows, corpus.corpus(640)["train"])
        self.assertTrue(all(r["expected"] in corpus.BINARY for r in rows))
        self.assertTrue(any(r["source"] == "contextual_train" for r in rows))
        weight = corpus.weights(rows)
        chrome = sum(w for r, w in zip(rows, weight) if r["app"].lower().removesuffix(".exe") == "chrome")
        self.assertLessEqual(chrome / sum(weight), .500001)

    def test_cleanup_preserves_document_and_site(self):
        row = dict(task="Write a report", title="Coast.pdf - Library - Google Chrome")
        self.assertEqual(clean(row)["title"], "Coast.pdf - Library")
        self.assertEqual(clean(clean(row)), clean(row))
        self.assertTrue(row["title"].endswith("Chrome"))
        for title in ("Google Chrome", "Firefox shortcuts", "Lease - Acrobat", "Home - YouTube"):
            self.assertEqual(clean(dict(row, title=title))["title"], title)

    def test_model_ignores_label_and_split_metadata(self):
        for name in ("overlap", "tfidf"):
            model = training.fit(name, self.rows["train"])
            dev = self.rows["dev"]
            altered = [dict(r, expected="review", source="other", group="unknown") for r in dev]
            np.testing.assert_allclose(training.margins(name, dev, model),
                                       training.margins(name, altered, model))

    def test_calibration_never_changes_decision_or_uses_ambiguous_labels(self):
        rows = self.rows["calibration"]
        scores = np.linspace(-1, 1, len(rows))
        fitted = training.calibrate(rows, scores)
        records = list(predictions(rows, scores, fitted))
        self.assertEqual([r["guess"] == "useful" for r in records], list(scores >= 0))
        altered = [dict(r, expected="review") if r["expected"] == "neutral" else r for r in rows]
        np.testing.assert_allclose(training.calibrate(altered, scores).coef_, fitted.coef_)
        self.assertEqual(metrics(records)["binary"], 320)

    def test_one_bad_side_fails_switch(self):
        example = dict(app="word", title="Budget", guess="useful", route="useful", confidence=.95)
        cases = [dict(example, expected=label) for label in ("useful", "distracting")]
        self.assertEqual(metrics(cases)["switches_correct"], 0)
        self.assertEqual(metrics(cases)["wrong_90"], 1)
        cases[1]["guess"] = "distracting"
        self.assertEqual(metrics(cases)["switches_correct"], 1)

    def test_gate_is_independent_of_test_labels(self):
        gate = fit_gate(data.load()["train"])
        cases = self.rows["dev"]
        altered = [dict(r, expected="useful") for r in cases]
        self.assertEqual(list(routed(gate, cases)), list(routed(gate, altered)))

    def test_live_cleanup_leaves_original_title_for_corrections(self):
        from unittest.mock import Mock
        from ml.window_text import window_vector

        classifier = Mock()
        window_vector(classifier, "  Learn  piano ", "Piano chords - YouTube - Google Chrome")
        classifier.vector.assert_called_once_with("Learn piano", "Piano chords - YouTube")

    def test_shared_confidence_uses_the_reserved_calibration_curve(self):
        from ml.confidence import BUNDLED_CONFIDENCE
        from ml.retraining import load

        self.assertEqual(load(None, None, None)[1], BUNDLED_CONFIDENCE)
