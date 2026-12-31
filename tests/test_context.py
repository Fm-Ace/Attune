"""Synthetic tests for offline context scoring, requiring no model downloads."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ml.classifier import USEFUL_CUTOFF
from ml.pipeline import context

CASE = dict(task="Check payroll", app="Teams.exe", title="  Mona - Google Chrome",
            prev_app="teams", prev_title="Mona payroll - Google Chrome")


class ContextTests(unittest.TestCase):
    def test_only_previous_and_current_inputs_affect_prediction(self):
        scorer = Mock()
        scorer.vector.side_effect = lambda task, title: np.array(
            [USEFUL_CUTOFF + (-0.2 if title == "Mona" else 0.4)]
        )
        scorer.weights = np.ones(1)
        coefficients = [0, 0.5, 0.5, 0]
        self.assertAlmostEqual(context.predict(CASE, coefficients, scorer), 0.2)
        edited = dict(CASE, expected="distracting", group="other", next_title="Secret")
        self.assertAlmostEqual(context.predict(edited, coefficients, scorer), 0.2)
        self.assertEqual([call.args for call in scorer.vector.call_args_list],
                         [("Check payroll", "Mona"), ("Check payroll", "Mona payroll")] * 2)

    def test_missing_history_navigation_and_strong_current_are_unchanged(self):
        for title in (None, "", " ", "New Tab"):
            row = dict(CASE, prev_title=title)
            self.assertEqual(context.fuse(row, -0.02, 0.9, [1, 0, 0, 0]), -0.02)
        self.assertEqual(context.fuse(dict(CASE, prev_app=""), -0.02, 1, [1, 0, 0, 0]), -0.02)
        for base in (-1.0, 0.6):
            self.assertEqual(context.fuse(CASE, base, -2 * base, [1, 0, 0, 0]), base)

    def test_score_never_uses_adjacent_row_as_prior(self):
        cases = [CASE, dict(CASE, prev_title=None)]
        with patch.object(context, "margins", return_value=np.array([0.3, 0.1, -0.1])) as scorer:
            self.assertEqual(context.score(cases), [(0.3, -0.1), (0.1, None)])
            self.assertEqual(scorer.call_args.args[1][-1]["title"], "Mona payroll")

    def test_shuffle_preserves_goals_and_is_reproducible(self):
        rows = [dict(CASE, task=str(i % 2)) for i in range(10)]
        indices = context.shuffled_indices(rows)
        self.assertEqual(indices, context.shuffled_indices(rows))
        self.assertEqual(sorted(indices), list(range(10)))
        for i, j in enumerate(indices):
            self.assertNotEqual(i, j)
            self.assertEqual(rows[i]["task"], rows[j]["task"])

    def test_distinguishes_history_from_task_switches(self):
        rows = [dict(CASE, expected=label, base="useful") for label in ("useful", "distracting")]
        rows += [dict(r, task=str(i), title="Timesheet") for i, r in enumerate(rows)]
        rows.append(dict(CASE, expected="review"))
        result = context.summary(rows, "base")
        self.assertEqual((result["binary"], result["correct"]), (4, 2))
        self.assertEqual((result["dependent"], result["incidental"]), (2, 2))
        self.assertEqual((result["history"], result["switches"]), (1, 1))
        self.assertEqual((result["history_correct"], result["switches_correct"]), (0, 0))

    def test_gate_checks_navigation_and_connection_without_app_shortcuts(self):
        weights = [3, -1, -3, -1]
        self.assertEqual(context.context_route(dict(CASE, title="New Tab"), weights), "neutral")
        row = dict(CASE, title="Mona")
        self.assertEqual(context.context_route(row, weights), "binary")
        self.assertEqual(context.context_route(dict(row, prev_title="News"), weights), "review")
        self.assertEqual(context.context_route(dict(row, app="Taskmgr.exe"), weights), "binary")
