from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler

from .data import WindowDataset, window_collate_fn


def create_dataloader(
    dataset: WindowDataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool,
    sampler: Sampler[int] | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=window_collate_fn,
    )


@torch.no_grad()
def infer_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    amp: bool,
    threshold: float,
) -> pd.DataFrame:
    model.eval()

    probs_all: list[np.ndarray] = []
    y_true_all: list[np.ndarray] = []
    meta_store: dict[str, list[Any]] = defaultdict(list)

    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    for x, y, meta in dataloader:
        x = x.to(device)
        with torch.autocast(device_type=autocast_device, enabled=amp and device.type == "cuda"):
            logits = model(x)
        probs = torch.sigmoid(logits).detach().cpu().numpy()

        probs_all.append(probs)
        y_true_all.append(y.detach().cpu().numpy())

        for key, values in meta.items():
            meta_store[key].extend(values)

    probs_concat = np.concatenate(probs_all, axis=0)
    y_true_concat = np.concatenate(y_true_all, axis=0)

    df = pd.DataFrame(meta_store)
    df["prob"] = probs_concat.astype(float)
    df["y_true"] = y_true_concat.astype(int)
    df["pred"] = (df["prob"].to_numpy() >= threshold).astype(int)
    return df


def ensemble_prediction_frames(
    prediction_frames: list[pd.DataFrame],
    threshold: float,
) -> pd.DataFrame:
    if not prediction_frames:
        raise ValueError("prediction_frames must not be empty")

    stacked = pd.concat(
        [df.assign(seed_id=i) for i, df in enumerate(prediction_frames)],
        ignore_index=True,
    )

    group_cols = [
        "subject_id",
        "subject_type",
        "file_name",
        "window_start",
        "window_end",
        "activity",
        "y_true",
    ]

    grouped = (
        stacked.groupby(group_cols, as_index=False)["prob"]
        .mean()
        .sort_values(["subject_id", "file_name", "window_start"])
        .reset_index(drop=True)
    )
    grouped["pred"] = (grouped["prob"].to_numpy() >= threshold).astype(int)
    return grouped
