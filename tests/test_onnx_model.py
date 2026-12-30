"""Optional integration checks for locally exported encoders, without downloads."""

import importlib.util
import unittest
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "ml" / "data" / "pipeline" / "onnx"


@unittest.skipUnless(
    (OUTPUT / "pair.int8.onnx").is_file() and importlib.util.find_spec("onnxruntime"),
    "Run python -m ml.pipeline.onnx_model with the optional ONNX dependencies",
)
class OnnxModelTests(unittest.TestCase):
    def test_parity_and_dynamic_lengths(self):
        import numpy as np

        from ml.classifier import USEFUL_CUTOFF, load_classifier
        from ml.pipeline.onnx_model import predict
        from ml.research.experiment import read

        rows = read("blind13b")[:8] + [
            {"app": "Chrome", "task": "Book a hotel", "title": "Rome " * 150},
            {"app": "Chrome", "task": "Pay bills", "title": "Rome " * 150},
        ]
        live = load_classifier()
        expected = np.array([
            float(live.vector(r["task"], r["title"]) @ live.weights) - USEFUL_CUTOFF
            for r in rows
        ])
        np.testing.assert_allclose(predict(rows, False), expected, atol=1e-4)
        scores = predict(rows, True)
        self.assertEqual(scores.shape, expected.shape)
        self.assertTrue(np.isfinite(scores).all())
        self.assertGreater(np.ptp(scores), 0)
        np.testing.assert_allclose(predict(rows[::-1], True), scores[::-1])
        self.assertEqual(predict([], True).shape, (0,))
