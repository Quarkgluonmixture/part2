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

    def _make_cfg(self, root: Path, train_dir: Path, val_dir: Path, variant: str, run_name: str) -> Path:
        cfg_path = root / f"config_{run_name}.yaml"
        cfg_obj = {
            "data": {
                "roots": [str(train_dir), str(val_dir)],
                "feature_set": "engineered",
                "emg_rms_window": 5,
            },
            "window": {"size": 60, "stride": 60, "label_ratio": 0.1},
            "model": {
                "variant": variant,
                "mocap_channels": 16,
                "emg_channels": 8,
                "fusion_channels": 24,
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
                "run_name": run_name,
                "threshold": 0.5,
                "threshold_tuning": {"enabled": True, "min": 0.1, "max": 0.9, "step": 0.2},
                "weighted_sampler": {"enabled": True},
            },
            "evaluate": {
                "threshold": 0.5,
                "bootstrap_iters": 10,
                "bootstrap_seed": 7,
                "top_error_plots": 2,
                "use_existing_pred": True,
                "save_confusion_plots": True,
            },
            "predict": {"checkpoint": "auto", "threshold": 0.5},
        }
        cfg_path.write_text(yaml.safe_dump(cfg_obj), encoding="utf-8")
        return cfg_path

    def _run_variant(self, cfg_path: Path, val_dir: Path) -> None:
        cfg = load_config(cfg_path)

        run_dir = run_train(cfg, fold="all")
        self.assertTrue((run_dir / "summary.json").exists())
        self.assertTrue((run_dir / "predictions_all_folds.csv").exists())
        # New training artifact for threshold calibration.
        self.assertTrue(any(run_dir.glob("fold_*/seed_42/val_predictions.csv")))

        eval_out = run_evaluate(cfg, checkpoint=str(run_dir))
        self.assertTrue((eval_out / "evaluation_summary.json").exists())
        self.assertTrue((eval_out / "evaluation_report.md").exists())
        # New evaluation artifacts.
        self.assertTrue((eval_out / "metrics_patient_only.json").exists())
        self.assertTrue((eval_out / "confusion_summary.csv").exists())
        self.assertTrue((eval_out / "confusion_matrices" / "overall.csv").exists())

        pred_csv = cfg_path.parent / f"pred_{cfg['train']['run_name']}.csv"
        run_predict(cfg, input_dir=str(val_dir), output_csv=str(pred_csv), checkpoint=str(run_dir))
        self.assertTrue(pred_csv.exists())

        pred_df = pd.read_csv(pred_csv)
        self.assertTrue(set(["subject_id", "file_name", "window_start", "window_end", "prob", "label"]).issubset(pred_df.columns))

    def test_train_evaluate_predict_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "train"
            val_dir = root / "validation"

            self._write_mat(train_dir / "C1N.mat", self._make_subject_array(240, 0.0))
            self._write_mat(train_dir / "P1N.mat", self._make_subject_array(240, 0.3))
            self._write_mat(val_dir / "P2N.mat", self._make_subject_array(240, 0.2))

            cfg_majority = self._make_cfg(
                root,
                train_dir,
                val_dir,
                variant="majority_baseline",
                run_name="smoke_majority",
            )
            self._run_variant(cfg_majority, val_dir)


if __name__ == "__main__":
    unittest.main()
