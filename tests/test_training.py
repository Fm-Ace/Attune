"""Exercise the trainer using temporary data, never a user's activity history"""

import importlib.util
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ml.predictions import predict
from ml.reviews import Reviews
from ml.training import WEEK, state
from review import command
from tracking.activity_log import ActivityLog


class Database(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "attune.db"
        log = ActivityLog(self.path)
        self.addCleanup(log.close)
        self.db = log.db
        self.store = Reviews(self.path)
        self.service = self.store.training

    def add(self, i):
        day = 19000 + i // 40
        self.db.execute(
            """INSERT INTO activity_log(id,start_time,app,title,task_context,idle)
            VALUES (?,?,'Chrome',?,?,0)""",
            (i + 1, day * 86400, f"page {i}", f"task {i // 4}"),
        )


class CommandTests(Database):
    def test_short_commands_use_the_same_training_controls(self):
        def run(line):
            return command(self.store, line)

        self.assertEqual(run("status"), run("training"))
        self.assertEqual(run("list"), run("recent"))
        self.assertIn("Training on", run("TRAIN   on"))
        self.assertIn("Auto activation on", run("auto on"))
        self.assertIn("Auto activation off", run("auto off"))
        with self.assertRaisesRegex(ValueError, "60"):
            run("train")
        self.assertIn("Cancelled", run("cancel"))
        self.assertIn("Rolled back", run("rollback"))
        self.assertIn("Training off", run("train off"))
        self.assertIn("train on", run("?"))
        with self.assertRaises(ValueError):
            run("clear")

    def test_opt_in_blind_review_skip_and_undo(self):
        def guess(*args):
            return "useful", 0.8, 0.4

        with patch("ml.predictions.random.random", return_value=0):
            self.add(0)
            predict(self.db, 1, guess)
            self.assertFalse(self.store.get(1)["pending"])
            self.assertIn("Training on", command(self.store, "training on"))
            for i in (1, 2):
                self.add(i)
                self.assertIn("Blind sample", predict(self.db, i + 1, guess))
        self.assertNotIn("useful", command(self.store, "samples"))
        self.assertEqual(command(self.store, "2").count("task 0"), 1)
        self.assertIsNone(self.store.recent(1)[0]["prediction"])
        with self.assertRaises(ValueError):
            command(self.store, "2 ok")
        command(self.store, "2 d")
        command(self.store, "3 skip")
        self.assertEqual(self.service.status()["samples"], {"answered": 1, "skipped": 1})
        self.assertEqual(self.service.status()["validation"], {"answers": 1, "correct": 0, "days": 1})
        command(self.store, "2 undo")
        self.assertEqual(self.service.status()["validation"]["answers"], 0)
        command(self.store, "2 u")
        self.assertNotIn("answered", self.service.status()["samples"])
        self.assertEqual(self.service.pending(), [])
        with self.assertRaisesRegex(ValueError, "60"):
            command(self.store, "training evaluate")
        command(self.store, "training off")
        with self.assertRaises(ValueError):
            command(self.store, "training auto on")

    def test_invalid_skip_id_leaves_terminal_usable(self):
        with self.assertRaises(ValueError):
            command(self.store, "9999999999999999999 skip")
        self.assertEqual(command(self.store, "samples"), "No pending samples.")

    def test_one_random_question_per_exact_context(self):
        self.service.configure(enabled=True)
        with patch("ml.predictions.random.random", return_value=0):
            for i in range(4):
                self.add(i)
                self.db.execute("UPDATE activity_log SET title='Repeated tab' WHERE id=?", (i + 1,))
                predict(self.db, i + 1, lambda *_: ("useful", 0.6, 0.2))
                if i == 1:
                    self.assertEqual(len(self.service.pending()), 1)
                    self.assertIsNone(self.store.get(2)["prediction"])
                    self.assertIn("Answer #1", command(self.store, "2"))
                    with self.assertRaisesRegex(ValueError, "#1"):
                        self.store.save(2, "confirm")
                    self.service.skip(1)
            self.assertEqual(self.service.pending(), [])
            self.assertEqual(self.service.status()["samples"], {"skipped": 1})


class Fixture:
    """A separable synthetic problem with an intentionally weak bundled model."""

    def __init__(self):
        import numpy as np

        self.weights = np.zeros(3)

    def audit(self):
        return [{"app": "Chrome", "title": "page 1", "task": "sample", "expected": "useful"}]

    def vector(self, task, title):
        import numpy as np

        return np.array([1.0 if int(title.split()[-1]) % 2 else -1.0, 0.7, 1.0])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires ML environment")
class TrainingTests(Database):
    def setUp(self):
        super().setUp()
        self.model = Fixture()
        self.service.configure(enabled=True, automatic=True)

    def populate(self, count=800, per_day=40):
        with self.db:
            for i in range(count):
                self.add(i)
                self.db.execute(
                    "UPDATE activity_log SET start_time=? WHERE id=?",
                    ((19000 + i // per_day) * 86400, i + 1),
                )
                label = "useful" if i % 2 else "distracting"
                self.db.execute(
                    "INSERT INTO activity_predictions VALUES (?, ?, 0.7, 'fixture')", (i + 1, label)
                )
                self.db.execute(
                    """INSERT INTO activity_reviews(activity_id,label,reviewed_at)
                    VALUES (?,?,datetime(?,'unixepoch'))""",
                    (i + 1, label, (19000 + i // per_day) * 86400),
                )
                self.db.execute(
                    "INSERT INTO review_samples VALUES (?,0,0.1,'answered',?)", (i + 1, i + 1)
                )

    def run_experiment(self):
        from ml.retraining import experiment, publish

        settings = state(self.db)
        job = experiment(self.db, self.model, settings)
        with self.assertRaises(StopIteration) as result:
            while True:
                next(job)
        publish(self.db, settings, result.exception.value)
        return state(self.db)["trial"]

    def batch(self, start, invert=False, count=100):
        with patch("ml.predictions.random.random", return_value=0):
            for i in range(start, start + count):
                self.add(i)
                predict(self.db, i + 1, self.model)
                self.store.save(i + 1, "useful" if bool(i % 2) != invert else "distracting")

    def test_fit_shadow_activate_monitor_and_restore(self):
        from ml.retraining import check_trial

        self.populate()
        trial = self.run_experiment()
        self.assertIsNotNone(trial, self.service.status()["comparison"])
        self.batch(800)
        self.assertEqual(self.store.get(802)["prediction"], "distracting")
        check_trial(self.db, state(self.db), self.model.weights)
        self.assertIsNone(state(self.db)["active"])
        with self.db:
            self.db.execute("UPDATE training_runs SET created=?", (time.time() - WEEK - 1,))
            self.db.execute("UPDATE training_trials SET candidate_ms=10,baseline_ms=10")
        self.service.configure(automatic=False)
        check_trial(self.db, state(self.db), self.model.weights)
        self.assertIsNone(state(self.db)["active"])
        self.service.configure(automatic=True)
        check_trial(self.db, state(self.db), self.model.weights)
        self.assertEqual(state(self.db)["active"], trial)
        self.batch(900, invert=True)
        self.assertEqual(self.store.get(902)["prediction"], "useful")
        self.assertIn("local-", self.store.get(902)["model_revision"])
        check_trial(self.db, state(self.db), self.model.weights)
        self.assertIsNone(state(self.db)["active"])
        self.assertFalse(state(self.db)["automatic"])

    def test_broken_trial_keeps_valid_active_model(self):
        self.populate()
        active = self.run_experiment()
        with self.db:
            self.db.execute("UPDATE training_state SET active=trial, trial=99999")
        self.batch(800, count=1)
        self.assertEqual(state(self.db)["active"], active)
        self.assertIsNone(state(self.db)["trial"])
        self.assertFalse(state(self.db)["automatic"])
        self.assertIn(f"/local-{active}", self.store.get(801)["model_revision"])

    def test_corrupt_candidate_falls_back_and_history_survives(self):
        self.populate()
        self.run_experiment()
        with self.db:
            self.db.execute("UPDATE training_runs SET digest='bad'")
            self.db.execute("UPDATE training_state SET active=trial,trial=NULL")
        self.add(800)
        predict(self.db, 801, self.model)
        self.assertIsNone(state(self.db)["active"])
        self.assertFalse(state(self.db)["automatic"])
        self.service.forget_model()
        self.assertEqual(self.service.status()["reviewed"], 800)
        self.assertIsNone(self.service.status()["comparison"])

    def test_undo_invalidates_trial_and_excludes_used_test_rows(self):
        from ml.evaluation import snapshot, split

        self.populate()
        self.assertTrue(self.run_experiment())
        self.assertEqual(split(snapshot(self.db))["test"], [])
        self.store.undo(1)
        self.assertIsNone(state(self.db)["trial"])
        self.assertIsNone(self.db.execute("SELECT weights FROM training_runs").fetchone()[0])

    def test_idle_scheduler_cancel_and_resource_stop(self):
        from ml.scheduler import Scheduler

        self.populate()
        scheduler = Scheduler(self.db, self.model)
        with patch("ml.scheduler.idle_on_ac", return_value=False):
            scheduler.step()
            self.assertIsNone(scheduler.job)
        with patch("ml.scheduler.idle_on_ac", return_value=True):
            with patch.object(scheduler, "resources", return_value=True):
                scheduler.step()
                self.assertIsNotNone(scheduler.job)
                self.service.cancel()
                scheduler.step()
                self.assertIsNone(scheduler.job)
            self.service.request_run()
            scheduler.check_after = 0
            with patch.object(scheduler, "resources", side_effect=MemoryError):
                scheduler.tick()
            self.assertIsNone(scheduler.job)
            self.assertIn("RAM", self.service.status()["reason"])

    def test_rejected_model_and_stale_results_cannot_activate(self):
        from ml.retraining import publish

        self.populate()
        settings = state(self.db)
        self.service.configure(automatic=False)
        with self.assertRaisesRegex(ValueError, "changed"):
            publish(self.db, settings, ({}, None, {}, False))
        self.model.weights[0] = 1
        self.assertIsNone(self.run_experiment())
        self.assertIsNone(self.service.status()["active"])
        self.assertIn("failed", self.service.status()["reason"])
        self.assertIn("F1 gain", command(self.store, "training"))

    def test_split_removes_overlap_conflicts_and_late_reviews(self):
        from ml.evaluation import snapshot, split

        self.populate()
        with self.db:
            self.db.execute("UPDATE activity_log SET title=' PAGE 799 ' WHERE id=1")
            self.db.execute("UPDATE activity_log SET task_context='TASK 199' WHERE id=2")
            self.db.execute("UPDATE activity_log SET title='page 2' WHERE id=4")
            self.db.execute("UPDATE activity_reviews SET reviewed_at='2030-01-01' WHERE activity_id=5")
        groups = split(snapshot(self.db))
        self.assertFalse({1, 2, 3, 4, 5} & {r.id for r in groups["fit"]})
        self.assertEqual(len(groups["test"]), 160)

    def test_manual_rollback_restart_and_clear(self):
        self.populate()
        trial = self.run_experiment()
        self.assertEqual(Reviews(self.path).training.status()["trial"], trial)
        self.service.rollback()
        self.assertIsNone(state(self.db)["trial"])
        self.assertFalse(state(self.db)["automatic"])
        with self.assertRaises(ValueError):
            self.service.clear_reviews()
        self.assertEqual(self.service.clear_reviews(confirm=True)["reviewed"], 0)
        self.assertIsNone(self.store.get(1)["review"])

    def test_small_history_still_requires_a_fresh_trial(self):
        from ml.retraining import check_trial

        self.populate(count=60, per_day=12)
        # Larger separation makes a reliable correction possible with few examples.
        vector = self.model.vector
        self.model.vector = lambda task, title: vector(task, title) * [10, 1, 1]
        self.service.request_run()
        trial = self.run_experiment()
        self.assertIsNotNone(trial, self.service.status())
        with self.db:
            self.db.execute("UPDATE training_runs SET created=?", (time.time() - WEEK - 1,))
        self.batch(800, count=23)
        check_trial(self.db, state(self.db), self.model.weights)
        self.assertIsNone(state(self.db)["active"])
        self.batch(823, count=1)
        with self.db:
            self.db.execute("UPDATE activity_log SET task_context='same' WHERE id>800")
        check_trial(self.db, state(self.db), self.model.weights)
        self.assertIsNone(state(self.db)["active"])
        self.assertIn("trial tasks", state(self.db)["reason"])
        with self.db:
            self.db.execute("UPDATE activity_log SET task_context='task '||((id-1)/4) WHERE id>800")
        with self.db:
            self.db.execute("UPDATE training_trials SET candidate_ms=10,baseline_ms=10")
        check_trial(self.db, state(self.db), self.model.weights)
        self.assertEqual(state(self.db)["active"], trial)
