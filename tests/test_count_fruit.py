import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from count_fruit import choose, scores
from prepare_fruit import polygons


class FruitChecks(unittest.TestCase):
    def test_balanced_errors_do_not_cancel_mae(self):
        stats = scores([0, 4], [2, 2])
        self.assertEqual((stats["mae"], stats["bias"], stats["rmse"], stats["wape"]), (2, 0, 2, 1))
        self.assertIsNone(scores([0], [0])["wape"])

    def test_validation_threshold(self):
        rows = [{"count": 1, "confidences": [.84,.14]}, {"count": 0, "confidences": [.31]}]
        best, _ = choose(rows)
        self.assertEqual(best["mae"], 0)
        self.assertGreater(best["threshold"], .31)

    def test_empty_and_invalid_labels(self):
        self.assertEqual(polygons("\n"), [])
        for label in ["1 0 0 0 1 1 0", "0 0 0 0 1 0 0", "0 0 0 0 1 nan 0"]:
            with self.assertRaises(ValueError):
                polygons(label)
