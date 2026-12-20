import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import focus
import set_task
from task_state import set_current_task


class FocusTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch.object(set_task, "DB_PATH", Path(folder.name) / "attune.db"))
        self.clock = self.enterContext(patch("focus.time.time", return_value=1000))
        self.assertEqual(focus.progress(), (0, None, None))

    def test_earned_once_after_deadline(self):
        focus.start("  Write  ", 25)
        xp, session, task = focus.progress()
        self.assertEqual((xp, session.task, task), (0, "Write", "Write"))
        with self.assertRaises(ValueError):
            focus.finish(session.id, confirm=True)
        self.clock.return_value += 1500
        self.assertEqual(focus.progress()[0], 0)
        focus.finish(session.id, confirm=True)
        with self.assertRaises(ValueError):
            focus.finish(session.id, confirm=True)
        self.assertEqual(focus.progress(), (25, None, None))

    def test_cancel_preserves_new_task_and_protects_next_session(self):
        focus.start("Read", 5)
        session = focus.progress()[1]
        with self.assertRaises(ValueError):
            focus.start("Write", 25)
        with set_task.task_database() as db:
            set_current_task(db, "Different task")
        focus.finish(session.id, confirm=False)
        self.assertEqual(focus.progress(), (0, None, "Different task"))
        focus.start("Read", 5)
        with self.assertRaises(ValueError):
            focus.finish(session.id, confirm=False)

    def test_invalid_input(self):
        for task, minutes in [(" ", 5), ("Plan", -1), ("Plan", 500)]:
            with self.assertRaises(ValueError):
                focus.start(task, minutes)
