from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from .config import save_effective_config
from .data import (
    DataRepository,
    WindowDataset,
    build_window_records,
    loso_subjects,
    split_train_test_records,
    split_train_val_subjects,
)
from .engine import create_dataloader, ensemble_prediction_frames, infer_model
from .metrics import aggregate_fold_metrics, compute_binary_metrics, metrics_from_prediction_frame
from .models import MajorityBaseline, build_model
from .utils import ensure_dir, now_run_name, resolve_device, save_json, set_seed


def _records_to_frame(records, prob: float) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "subject_id": [r.subject_id for r in records],
            "subject_type": [r.subject_type for r in records],
            "file_name": [r.file_name for r in records],
            "window_start": [r.window_start for r in records],
            "window_end": [r.window_end for r in records],
            "activity": [r.activity for r in records],
            "y_true": [r.label for r in records],
            "prob": [prob for _ in records],
        }
    )
    return df


def _train_one_seed(
    cfg: dict[str, Any],
    repository: DataRepository,
    files,
    train_records,
    val_records,
    test_records,
    train_subject_ids,
    val_subject_ids,
    test_subject,
    seed: int,
    fold_dir: Path,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, float], Path]:
    set_seed(seed)

    seed_dir = ensure_dir(fold_dir / f"seed_{seed}")

    threshold = float(cfg["train"]["threshold"])
    batch_size = int(cfg["train"]["batch_size"])
    num_workers = int(cfg["train"]["num_workers"])
    pin_memory = bool(cfg["train"]["pin_memory"])

    model_obj = build_model(cfg["model"])

    if isinstance(model_obj, MajorityBaseline):
        labels = [r.label for r in train_records]
        model_obj.fit(labels)
        prob = model_obj.positive_probability

        val_df = _records_to_frame(val_records, prob)
        val_df["pred"] = (val_df["prob"].to_numpy() >= threshold).astype(int)
        val_metrics = metrics_from_prediction_frame(val_df, threshold=threshold)

        test_df = _records_to_frame(test_records, prob)
        test_df["pred"] = (test_df["prob"].to_numpy() >= threshold).astype(int)

        ckpt = {
            "is_majority_baseline": True,
            "positive_probability": float(prob),
            "model_config": cfg["model"],
            "seed": seed,
            "fold_subject": test_subject,
            "train_subjects": sorted(train_subject_ids),
            "val_subjects": sorted(val_subject_ids),
            "normalization": {
                "mean": feature_mean.tolist(),
                "std": feature_std.tolist(),
            },
            "threshold": threshold,
            "val_metrics": val_metrics,
        }
        ckpt_path = seed_dir / "best.pt"
        torch.save(ckpt, ckpt_path)

        history = pd.DataFrame([{"epoch": 0, "train_loss": np.nan, **val_metrics}])
        history.to_csv(seed_dir / "history.csv", index=False)

        test_df.to_csv(seed_dir / "test_predictions.csv", index=False)
        save_json(val_metrics, seed_dir / "best_val_metrics.json")
        return test_df, val_metrics, ckpt_path

    model = model_obj.to(device)

    train_dataset = WindowDataset(repository, train_records, feature_mean, feature_std)
    val_dataset = WindowDataset(repository, val_records, feature_mean, feature_std)
    test_dataset = WindowDataset(repository, test_records, feature_mean, feature_std)

    train_loader = create_dataloader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )
    val_loader = create_dataloader(
        val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    test_loader = create_dataloader(
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )

    train_labels = np.array([r.label for r in train_records], dtype=np.int32)
    pos = int(np.sum(train_labels == 1))
    neg = int(np.sum(train_labels == 0))
    pos_weight_value = float(neg / max(pos, 1))
    pos_weight = torch.tensor(pos_weight_value, device=device, dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    amp_enabled = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp_enabled)

    max_epoch = int(cfg["train"]["max_epoch"])
    early_stop = int(cfg["train"]["early_stop"])
    grad_clip = float(cfg["train"]["grad_clip"])

    best_score = -np.inf
    best_epoch = -1
    best_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    history_rows: list[dict[str, float]] = []
    train_start = perf_counter()

    for epoch in range(1, max_epoch + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        iterator = tqdm(train_loader, desc=f"fold={test_subject} seed={seed} epoch={epoch}", leave=False)

        for x, y, _meta in iterator:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()

            batch_size_actual = int(x.shape[0])
            running_loss += float(loss.detach().item()) * batch_size_actual
            n_samples += batch_size_actual

        train_loss = running_loss / max(n_samples, 1)

        val_df = infer_model(
            model,
            val_loader,
            device=device,
            amp=amp_enabled,
            threshold=threshold,
        )
        val_metrics = metrics_from_prediction_frame(val_df, threshold=threshold)
        val_score = float(val_metrics["macro_f1"])

        row = {"epoch": float(epoch), "train_loss": float(train_loss), **val_metrics}
        history_rows.append(row)

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= early_stop:
            break

    train_seconds = perf_counter() - train_start

    if best_state is None:
        raise RuntimeError("No valid model state was saved during training")

    model.load_state_dict(best_state)

    ckpt = {
        "is_majority_baseline": False,
        "model_state_dict": best_state,
        "model_config": cfg["model"],
        "seed": seed,
        "fold_subject": test_subject,
        "train_subjects": sorted(train_subject_ids),
        "val_subjects": sorted(val_subject_ids),
        "normalization": {
            "mean": feature_mean.tolist(),
            "std": feature_std.tolist(),
        },
        "threshold": threshold,
        "best_epoch": int(best_epoch),
        "best_val_metrics": best_metrics,
        "train_seconds": float(train_seconds),
    }
    ckpt_path = seed_dir / "best.pt"
    torch.save(ckpt, ckpt_path)

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(seed_dir / "history.csv", index=False)
    save_json(best_metrics, seed_dir / "best_val_metrics.json")

    test_df = infer_model(
        model,
        test_loader,
        device=device,
        amp=amp_enabled,
        threshold=threshold,
    )
    test_df.to_csv(seed_dir / "test_predictions.csv", index=False)

    if bool(cfg["train"]["save_train_predictions"]):
        train_loader_eval = create_dataloader(
            train_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            shuffle=False,
        )
        train_df = infer_model(model, train_loader_eval, device=device, amp=amp_enabled, threshold=threshold)
        train_df.to_csv(seed_dir / "train_predictions.csv", index=False)

    return test_df, best_metrics, ckpt_path


def _save_fold_normalization(fold_dir: Path, feature_mean: np.ndarray, feature_std: np.ndarray) -> None:
    np.savez(fold_dir / "normalization.npz", mean=feature_mean, std=feature_std)


def run_train(cfg: dict[str, Any], fold: str) -> Path:
    repository = DataRepository(cfg["data"]["roots"])
    files = repository.discover_files()

    window_cfg = cfg["window"]
    records = build_window_records(
        repository=repository,
        files=files,
        window_size=int(window_cfg["size"]),
        stride=int(window_cfg["stride"]),
        label_ratio=float(window_cfg["label_ratio"]),
        inference=False,
    )

    all_subjects = loso_subjects(records)
    if fold == "all":
        fold_subjects = all_subjects
    else:
        if fold not in all_subjects:
            raise ValueError(f"Unknown subject for --fold: {fold}. Available: {all_subjects}")
        fold_subjects = [fold]

    run_name = cfg["train"]["run_name"] or now_run_name("loso")
    run_dir = ensure_dir(Path(cfg["train"]["output_dir"]) / run_name)
    save_effective_config(cfg, run_dir / "effective_config.yaml")

    device = resolve_device(cfg["train"]["device"])

    fold_metrics_rows: list[dict[str, float]] = []
    all_fold_predictions: list[pd.DataFrame] = []

    for test_subject in fold_subjects:
        fold_dir = ensure_dir(run_dir / f"fold_{test_subject}")

        train_records_all, test_records = split_train_test_records(records, test_subject)
        train_subjects = sorted({r.subject_id for r in train_records_all})

        val_subjects = split_train_val_subjects(
            train_subjects,
            seed=int(cfg["train"]["seeds"][0]),
            val_ratio=float(cfg["cv"]["val_ratio"]),
            min_subjects=int(cfg["cv"]["val_min_subjects"]),
        )
        if not val_subjects:
            val_subjects = [train_subjects[0]]

        train_records = [r for r in train_records_all if r.subject_id not in set(val_subjects)]
        val_records = [r for r in train_records_all if r.subject_id in set(val_subjects)]

        if not train_records:
            raise RuntimeError(f"Empty train set in fold {test_subject}")
        if not val_records:
            raise RuntimeError(f"Empty validation set in fold {test_subject}")

        train_subject_ids = {r.subject_id for r in train_records}
        feature_mean, feature_std = repository.compute_feature_stats(train_subject_ids, files)
        _save_fold_normalization(fold_dir, feature_mean, feature_std)

        seed_prediction_frames: list[pd.DataFrame] = []

        for seed in cfg["train"]["seeds"]:
            seed = int(seed)
            seed_df, best_val_metrics, ckpt_path = _train_one_seed(
                cfg=cfg,
                repository=repository,
                files=files,
                train_records=train_records,
                val_records=val_records,
                test_records=test_records,
                train_subject_ids=train_subject_ids,
                val_subject_ids=set(val_subjects),
                test_subject=test_subject,
                seed=seed,
                fold_dir=fold_dir,
                feature_mean=feature_mean,
                feature_std=feature_std,
                device=device,
            )
            seed_prediction_frames.append(seed_df)
            save_json(best_val_metrics, fold_dir / f"best_val_metrics_seed_{seed}.json")

        ensemble_df = ensemble_prediction_frames(
            seed_prediction_frames,
            threshold=float(cfg["train"]["threshold"]),
        )
        ensemble_df.to_csv(fold_dir / "ensemble_predictions.csv", index=False)

        fold_metrics = metrics_from_prediction_frame(
            ensemble_df,
            threshold=float(cfg["train"]["threshold"]),
        )
        fold_metrics["fold_subject"] = test_subject
        fold_metrics["n_subjects"] = 1.0

        save_json(fold_metrics, fold_dir / "fold_metrics.json")
        fold_metrics_rows.append(fold_metrics)
        all_fold_predictions.append(ensemble_df.assign(fold_subject=test_subject))

    fold_metrics_df = pd.DataFrame(fold_metrics_rows)
    fold_metrics_df.to_csv(run_dir / "fold_metrics.csv", index=False)

    all_predictions_df = pd.concat(all_fold_predictions, ignore_index=True)
    all_predictions_df.to_csv(run_dir / "predictions_all_folds.csv", index=False)

    overall_metrics = compute_binary_metrics(
        y_true=all_predictions_df["y_true"].to_numpy(dtype=int),
        y_prob=all_predictions_df["prob"].to_numpy(dtype=float),
        threshold=float(cfg["train"]["threshold"]),
    )
    fold_agg = aggregate_fold_metrics([{k: v for k, v in fm.items() if k != "fold_subject"} for fm in fold_metrics_rows])

    summary = {
        "run_dir": str(run_dir),
        "device": str(device),
        "n_folds": len(fold_subjects),
        "subjects": fold_subjects,
        "overall_metrics": overall_metrics,
        "fold_aggregate": fold_agg,
    }
    save_json(summary, run_dir / "summary.json")

    return run_dir
