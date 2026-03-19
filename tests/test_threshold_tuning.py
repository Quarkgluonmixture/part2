from __future__ import annotations

import unittest

import pandas as pd

from affecting.trainer import _select_threshold_from_frame


class TestThresholdTuning(unittest.TestCase):
    def _cfg(self) -> dict:
        return {
            "train": {
                "threshold_tuning": {
                    "enabled": True,
                    "min": 0.1,
                    "max": 0.9,
                    "step": 0.1,
                }
            }
        }

    def test_threshold_sweep_improves_macro_f1(self) -> None:
        df = pd.DataFrame(
            {
                "y_true": [1, 1, 0, 0],
                "prob": [0.46, 0.45, 0.30, 0.20],
            }
        )
        best_threshold, metrics = _select_threshold_from_frame(df, self._cfg(), default_threshold=0.5)
        self.assertLess(best_threshold, 0.5)
        self.assertGreater(metrics["macro_f1"], 0.5)

    def test_all_negative_labels_does_not_crash(self) -> None:
        df = pd.DataFrame(
            {
                "y_true": [0, 0, 0, 0],
                "prob": [0.1, 0.2, 0.7, 0.8],
            }
        )
        best_threshold, metrics = _select_threshold_from_frame(df, self._cfg(), default_threshold=0.5)
        self.assertTrue(0.0 <= best_threshold <= 1.0)
        self.assertIn("macro_f1", metrics)


if __name__ == "__main__":
    unittest.main()
