from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .data import DataRepository, WindowDataset, build_window_records
from .engine import create_dataloader, infer_model
from .models import MajorityBaseline, build_model
from .utils import resolve_device


def _resolve_checkpoint_source(cfg: dict[str, Any], checkpoint: str | None) -> list[Path]:
    source = checkpoint if checkpoint is not None else cfg["predict"].get("checkpoint", "auto")

    if source == "auto":
        output_root = Path(cfg["train"]["output_dir"])
        candidates = [p for p in output_root.iterdir() if p.is_dir() and (p / "effective_config.yaml").exists()]
        if not candidates:
            raise FileNotFoundError(f"No run directories found in {output_root}")
        run_dir = max(candidates, key=lambda p: p.stat().st_mtime)
    else:
        path = Path(source)
        if path.is_dir():
            run_dir = path
        elif path.is_file():
            return [path]
        else:
            raise FileNotFoundError(f"Checkpoint source not found: {source}")

    ckpts = sorted(run_dir.glob("fold_*/seed_*/best.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found under {run_dir}")
    return ckpts


def _ensemble_prediction_frames(frames: list[pd.DataFrame], threshold: float) -> pd.DataFrame:
    if not frames:
        raise ValueError("No prediction frames to ensemble")

    stacked = pd.concat([df.assign(model_idx=i) for i, df in enumerate(frames)], ignore_index=True)
    group_cols = ["subject_id", "file_name", "window_start", "window_end"]
    out = stacked.groupby(group_cols, as_index=False)["prob"].mean()
    out["label"] = (out["prob"] >= threshold).astype(int)
    return out.sort_values(["subject_id", "file_name", "window_start"]).reset_index(drop=True)


def run_predict(
    cfg: dict[str, Any],
    input_dir: str,
    output_csv: str,
    checkpoint: str | None = None,
) -> Path:
    checkpoint_paths = _resolve_checkpoint_source(cfg, checkpoint)
    threshold = float(cfg["predict"]["threshold"])

    repository = DataRepository([input_dir])
    files = repository.discover_files()

    records = build_window_records(
        repository=repository,
        files=files,
        window_size=int(cfg["window"]["size"]),
        stride=int(cfg["window"]["stride"]),
        label_ratio=float(cfg["window"]["label_ratio"]),
        inference=True,
    )

    device = resolve_device(cfg["train"]["device"])
    amp_enabled = bool(cfg["train"]["amp"]) and device.type == "cuda"

    prediction_frames: list[pd.DataFrame] = []

    for ckpt_path in checkpoint_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu")

        if ckpt.get("is_majority_baseline", False):
            model = MajorityBaseline(float(ckpt["positive_probability"]))
            probs = model.predict_prob(len(records)).numpy()
            frame = pd.DataFrame(
                {
                    "subject_id": [r.subject_id for r in records],
                    "file_name": [r.file_name for r in records],
                    "window_start": [r.window_start for r in records],
                    "window_end": [r.window_end for r in records],
                    "prob": probs,
                }
            )
            prediction_frames.append(frame)
            continue

        mean = np.asarray(ckpt["normalization"]["mean"], dtype=np.float32)
        std = np.asarray(ckpt["normalization"]["std"], dtype=np.float32)
        feature_cfg = ckpt.get("feature_config", {})
        feature_set = str(feature_cfg.get("feature_set", cfg["data"].get("feature_set", "raw")))
        emg_rms_window = int(feature_cfg.get("emg_rms_window", cfg["data"].get("emg_rms_window", 9)))

        dataset = WindowDataset(
            repository,
            records,
            mean,
            std,
            feature_set=feature_set,
            emg_rms_window=emg_rms_window,
        )
        dataloader = create_dataloader(
            dataset,
            batch_size=int(cfg["train"]["batch_size"]),
            num_workers=int(cfg["train"]["num_workers"]),
            pin_memory=bool(cfg["train"]["pin_memory"]),
            shuffle=False,
        )

        model = build_model(ckpt["model_config"])
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Checkpoint model is not a torch module")
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)

        pred_df = infer_model(model, dataloader, device=device, amp=amp_enabled, threshold=threshold)
        pred_df = pred_df[["subject_id", "file_name", "window_start", "window_end", "prob"]].copy()
        prediction_frames.append(pred_df)

    ensemble_df = _ensemble_prediction_frames(prediction_frames, threshold=threshold)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ensemble_df.to_csv(output_path, index=False)
    return output_path
