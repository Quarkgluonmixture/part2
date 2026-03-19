from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.io as sio

from affecting.data import DataRepository, WindowDataset, build_window_records, get_feature_layout


class TestDataPipeline(unittest.TestCase):
    def _write_mat(self, path: Path, arr: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sio.savemat(path, {"data": arr.astype(np.float32)})

    def test_window_label_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train"
            arr = np.zeros((360, 78), dtype=np.float32)
            arr[:, :70] = 1.0
            arr[:18, 72] = 1.0
            arr[180 : 180 + 17, 72] = 1.0

            self._write_mat(root / "P1N.mat", arr)

            repo = DataRepository([root])
            files = repo.discover_files()
            records = build_window_records(
                repository=repo,
                files=files,
                window_size=180,
                stride=180,
                label_ratio=0.1,
                inference=False,
            )
            self.assertEqual(len(records), 2)
            self.assertEqual([r.label for r in records], [1, 0])

    def test_feature_columns_do_not_include_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train"
            arr = np.zeros((220, 78), dtype=np.float32)
            arr[:, :70] = np.arange(70, dtype=np.float32)
            arr[:, 70:] = 999.0
            self._write_mat(root / "C2D.mat", arr)

            repo = DataRepository([root])
            files = repo.discover_files()
            records = build_window_records(
                repository=repo,
                files=files,
                window_size=180,
                stride=45,
                label_ratio=0.1,
                inference=False,
            )
            mean = np.zeros(70, dtype=np.float32)
            std = np.ones(70, dtype=np.float32)
            dataset = WindowDataset(repo, records, mean, std)

            sample = dataset[0]
            x = sample["x"].numpy()
            self.assertEqual(x.shape, (180, 70))
            self.assertTrue(np.allclose(x[0], np.arange(70, dtype=np.float32)))

    def test_engineered_feature_shape_and_label_leak_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train"
            arr = np.zeros((240, 78), dtype=np.float32)
            arr[:, :70] = 2.0
            arr[:, 70:] = 999.0
            self._write_mat(root / "P3N.mat", arr)

            repo = DataRepository([root])
            files = repo.discover_files()
            records = build_window_records(
                repository=repo,
                files=files,
                window_size=120,
                stride=120,
                label_ratio=0.1,
                inference=False,
            )
            layout = get_feature_layout("engineered")
            mean = np.zeros(layout["total_dim"], dtype=np.float32)
            std = np.ones(layout["total_dim"], dtype=np.float32)
            dataset = WindowDataset(
                repo,
                records,
                mean,
                std,
                feature_set="engineered",
                emg_rms_window=9,
            )

            sample = dataset[0]
            x = sample["x"].numpy()
            self.assertEqual(x.shape, (120, layout["total_dim"]))
            # Raw features are constant 2.0; derivative channels should be near 0.
            self.assertTrue(np.allclose(x[:, :66], 2.0))
            self.assertTrue(np.allclose(x[:, 66:198], 0.0, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
