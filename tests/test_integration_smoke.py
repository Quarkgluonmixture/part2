from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import yaml

from affecting.config import load_config
from affecting.evaluator import run_evaluate
from affecting.predict import run_predict
from affecting.trainer import run_train


class TestIntegrationSmoke(unittest.TestCase):
    def _write_mat(self, path: Path, arr: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sio.savemat(path, {"data": arr.astype(np.float32)})

    def _make_subject_array(self, n_frames: int, positive_ratio: float) -> np.ndarray:
        arr = np.zeros((n_frames, 78), dtype=np.float32)
        arr[:, :66] = np.random.randn(n_frames, 66).astype(np.float32)
        arr[:, 66:70] = np.random.randn(n_frames, 4).astype(np.float32)
        arr[:, 70] = np.random.randint(0, 5, size=n_frames)
        n_pos = int(n_frames * positive_ratio)
        arr[:n_pos, 72] = 1.0
        return arr

    def test_train_evaluate_predict_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "train"
            val_dir = root / "validation"

            self._write_mat(train_dir / "C1N.mat", self._make_subject_array(240, 0.0))
            self._write_mat(train_dir / "P1N.mat", self._make_subject_array(240, 0.3))
            self._write_mat(val_dir / "P2N.mat", self._make_subject_array(240, 0.2))

            cfg_path = root / "config.yaml"
            cfg_obj = {
                "data": {"roots": [str(train_dir), str(val_dir)]},
                "window": {"size": 60, "stride": 60, "label_ratio": 0.1},
                "model": {
                    "variant": "single_branch_tcn",
                    "mocap_channels": 16,
                    "emg_channels": 8,
                    "transformer_layers": 1,
                    "transformer_heads": 2,
                    "dropout": 0.1,
                },
                "train": {
                    "seeds": [42],
                    "batch_size": 8,
                    "max_epoch": 1,
                    "early_stop": 1,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "grad_clip": 1.0,
                    "amp": False,
                    "num_workers": 0,
                    "pin_memory": False,
                    "device": "cpu",
                    "output_dir": str(root / "out"),
                    "run_name": "smoke",
                    "threshold": 0.5,
                },
                "evaluate": {
                    "threshold": 0.5,
                    "bootstrap_iters": 10,
                    "bootstrap_seed": 7,
                    "top_error_plots": 2,
                },
                "predict": {"checkpoint": "auto", "threshold": 0.5},
            }
            cfg_path.write_text(yaml.safe_dump(cfg_obj), encoding="utf-8")

            cfg = load_config(cfg_path)

            run_dir = run_train(cfg, fold="all")
            self.assertTrue((run_dir / "summary.json").exists())
            self.assertTrue((run_dir / "predictions_all_folds.csv").exists())

            eval_out = run_evaluate(cfg, checkpoint=str(run_dir))
            self.assertTrue((eval_out / "evaluation_summary.json").exists())
            self.assertTrue((eval_out / "evaluation_report.md").exists())

            pred_csv = root / "pred.csv"
            run_predict(cfg, input_dir=str(val_dir), output_csv=str(pred_csv), checkpoint=str(run_dir))
            self.assertTrue(pred_csv.exists())

            pred_df = pd.read_csv(pred_csv)
            self.assertTrue(set(["subject_id", "file_name", "window_start", "window_end", "prob", "label"]).issubset(pred_df.columns))


if __name__ == "__main__":
    unittest.main()
