from __future__ import annotations

import unittest

from affecting.data import WindowRecord, split_train_test_records, split_train_val_subjects


class TestSplitLogic(unittest.TestCase):
    def test_loso_keeps_subject_nd_together(self) -> None:
        records = [
            WindowRecord("P1", "P", "P1N.mat", "P1N.mat", 0, 180, 1, 1),
            WindowRecord("P1", "P", "P1D.mat", "P1D.mat", 45, 225, 0, 1),
            WindowRecord("C2", "C", "C2N.mat", "C2N.mat", 0, 180, 0, 1),
            WindowRecord("C2", "C", "C2D.mat", "C2D.mat", 45, 225, 0, 1),
        ]

        train_records, test_records = split_train_test_records(records, test_subject="P1")

        self.assertTrue(all(r.subject_id == "P1" for r in test_records))
        self.assertTrue(all(r.subject_id != "P1" for r in train_records))

    def test_validation_subject_sampling(self) -> None:
        subjects = ["C1", "C2", "P1", "P2", "P3"]
        val_subjects = split_train_val_subjects(subjects, seed=42, val_ratio=0.4, min_subjects=1)
        self.assertGreaterEqual(len(val_subjects), 1)
        self.assertLess(len(val_subjects), len(subjects))


if __name__ == "__main__":
    unittest.main()
