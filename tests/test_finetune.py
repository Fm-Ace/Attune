"""Check training behavior on tiny synthetic examples without downloading models."""
import unittest

import numpy as np
import torch

from ml.pipeline.evaluate_tuned import adjust, choose_mix, shuffle_previous
from ml.pipeline.finetune import batches, inputs, objective


class FineTuneTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(app="Word", title="Invoice", task="Collect rent", expected="useful",
                 group="mail", prev_app="Mail", prev_title="Rent due"),
            dict(app="Word", title="Invoice", task="Collect rent", expected="distracting",
                 group="mail", prev_app="Mail", prev_title="Holiday invoice"),
            dict(app="Maps", title="New route", task="Find gym", expected="useful",
                 group="gym", prev_app="Gym", prev_title="Class times"),
        ]

    def test_keep_opposing_rows_together(self):
        groups = list(batches(self.rows, 2, 42))
        self.assertIn({0, 1}, [set(g) for g in groups])
        self.assertEqual(sorted(sum(groups, [])), [0, 1, 2])

    def test_ranking_gradient_favors_useful(self):
        scores = torch.zeros(3, requires_grad=True)
        objective(scores, self.rows, torch.ones(3)).backward()
        self.assertLess(scores.grad[0], scores.grad[2])
        self.assertGreater(scores.grad[1], 0)

    def test_prior_is_optional_and_metadata_is_hidden(self):
        _, old = inputs(self.rows, False)
        _, new = inputs(self.rows, True)
        self.assertEqual(old[0], old[1])
        self.assertNotEqual(new[0], new[1])
        altered = [dict(r, expected="distracting", group="secret", source="hidden") for r in self.rows]
        self.assertEqual(inputs(altered, True), inputs(self.rows, True))
        missing = [dict(r, prev_title="") for r in self.rows]
        self.assertEqual(inputs(missing, True), inputs(missing, False))

    def test_counterfactual_preserves_current_window(self):
        other = shuffle_previous(self.rows)
        self.assertEqual(inputs(other, False), inputs(self.rows, False))
        self.assertTrue(all(a["prev_title"] != b["prev_title"] for a, b in zip(self.rows, other)))

    def test_reject_reversed_prediction(self):
        base = np.array([1., -1., 1.])
        self.assertEqual(choose_mix(base, -base, self.rows)[0], 0.)


    def test_strong_evidence_or_absent_history_keeps_baseline(self):
        base = np.array([-.7, -.1, .2, .8])
        np.testing.assert_array_equal(adjust(base, np.zeros(4), 5), base)
        changed = adjust(base, np.array([1., 1., -1., -1.]), 1)
        np.testing.assert_allclose(changed, [-.7, .4, -.3, .8])
