import importlib
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch


class CompatibilityTests(unittest.TestCase):
    def test_legacy_imports_and_commands_delegate_to_attune(self):
        for old, new in (("focuscoach", "attune"), ("run_focuscoach", "run_attune")):
            with self.subTest(old=old):
                module = importlib.import_module(new)
                legacy = importlib.import_module(old)
                self.assertIs(legacy.main, module.main)
                with patch.object(module, "main", return_value=7) as main:
                    with self.assertRaises(SystemExit) as exit_result:
                        runpy.run_path(str(Path(legacy.__file__)), run_name="__main__")
                self.assertEqual(exit_result.exception.code, 7)
                main.assert_called_once_with()
