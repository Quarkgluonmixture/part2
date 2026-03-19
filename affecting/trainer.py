from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler
from tqdm import tqdm

from .config import save_effective_config
from .data import (
    DataRepository,
    WindowDataset,
    build_window_records,
    get_feature_layout,
    loso_subjects,
    split_train_test_records,
    split_train_val_subjects,
)
from .engine import create_dataloader, ensemble_prediction_frames, infer_model
from .metrics import aggregate_fold_metrics, metrics_from_prediction_frame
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


def _apply_threshold(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df.copy()
    out["pred"] = (out["prob"].to_numpy() >= float(threshold)).astype(int)
    return out


def _threshold_grid(cfg: dict[str, Any], default_threshold: float) -> list[float]:
    tuning = cfg["train"]["threshold_tuning"]
    if not bool(tuning["enabled"]):
        return [float(default_threshold)]

    lo = float(tuning["min"])
    hi = float(tuning["max"])
    step = float(tuning["step"])
    if step <= 0 or hi < lo:
        return [float(default_threshold)]

    grid = np.arange(lo, hi + step * 0.5, step, dtype=np.float64)
    grid = np.clip(grid, 0.0, 1.0)
    grid = sorted({round(float(x), 6) for x in grid} | {round(float(default_threshold), 6)})
    return [float(x) for x in grid]


def _select_threshold_from_frame(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    default_threshold: float,
) -> tuple[float, dict[str, float]]:
    best_threshold = float(default_threshold)
    best_metrics = metrics_from_prediction_frame(df, threshold=best_threshold)
    best_key = (
        float(best_metrics["macro_f1"]),
        float(best_metrics["f1_pos"]),
        float(best_metrics["recall_pos"]),
        -abs(best_threshold - float(default_threshold)),
    )

    for threshold in _threshold_grid(cfg, default_threshold):
        metrics = metrics_from_prediction_frame(df, threshold=threshold)
        key = (
            float(metrics["macro_f1"]),
            float(metrics["f1_pos"]),
            float(metrics["recall_pos"]),
            -abs(threshold - float(default_threshold)),
        )
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def _build_weighted_sampler(train_records) -> WeightedRandomSampler:
    labels = np.array([int(r.label) for r in train_records], dtype=np.int64)
    count_pos = int(np.sum(labels == 1))
    count_neg = int(np.sum(labels == 0))

    w_pos = 1.0 / max(count_pos, 1)
    w_neg = 1.0 / max(count_neg, 1)
    sample_weights = np.where(labels == 1, w_pos, w_neg).astype(np.float64)

    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def _train_one_seed(
    cfg: dict[str, Any],
    repository: DataRepository,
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
    feature_set: str,
    emg_rms_window: int,
    feature_layout: dict[str, int],
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float], Path]:
    set_seed(seed)

    seed_dir = ensure_dir(fold_dir / f"seed_{seed}")

    threshold_base = float(cfg["train"]["threshold"])
    batch_size = int(cfg["train"]["batch_size"])
    num_workers = int(cfg["train"]["num_workers"])
    pin_memory = bool(cfg["train"]["pin_memory"])

    print(
        f"[train] fold={test_subject} seed={seed} device={device} batch_size={batch_size} "
        f"train={len(train_records)} val={len(val_records)} test={len(test_records)}",
        flush=True,
    )

    model_cfg = dict(cfg["model"])
    model_cfg["mocap_input_dim"] = int(feature_layout["mocap_dim"])
    model_cfg["emg_input_dim"] = int(feature_layout["emg_dim"])
    model_cfg["total_input_dim"] = int(feature_layout["total_dim"])

    model_obj = build_model(model_cfg)

    if isinstance(model_obj, MajorityBaseline):
        labels = [r.label for r in train_records]
        model_obj.fit(labels)
        prob = model_obj.positive_probability

        val_df_raw = _records_to_frame(val_records, prob)
        best_threshold, val_metrics = _select_threshold_from_frame(val_df_raw, cfg, default_threshold=threshold_base)
        val_df = _apply_threshold(val_df_raw, threshold=best_threshold)

        test_df_raw = _records_to_frame(test_records, prob)
        test_df = _apply_threshold(test_df_raw, threshold=best_threshold)

        ckpt = {
            "is_majority_baseline": True,
            "positive_probability": float(prob),
            "model_config": model_cfg,
            "seed": seed,
            "fold_subject": test_subject,
            "train_subjects": sorted(train_subject_ids),
            "val_subjects": sorted(val_subject_ids),
            "normalization": {
                "mean": feature_mean.tolist(),
                "std": feature_std.tolist(),
            },
            "feature_config": {
                "feature_set": feature_set,
                "emg_rms_window": int(emg_rms_window),
            },
            "model_input_layout": feature_layout,
            "threshold": float(best_threshold),
            "base_threshold": float(threshold_base),
            "val_metrics": val_metrics,
        }
        ckpt_path = seed_dir / "best.pt"
        torch.save(ckpt, ckpt_path)

        history = pd.DataFrame([{"epoch": 0, "threshold": best_threshold, "train_loss": np.nan, **val_metrics}])
        history.to_csv(seed_dir / "history.csv", index=False)

        val_df.to_csv(seed_dir / "val_predictions.csv", index=False)
        test_df.to_csv(seed_dir / "test_predictions.csv", index=False)
        save_json(val_metrics, seed_dir / "best_val_metrics.json")
        return test_df, val_df, val_metrics, ckpt_path

    if device.type == "cuda":
        print(f"[train] fold={test_subject} seed={seed} cuda_prewarm_start", flush=True)
        _ = torch.empty(1, device=device)
        torch.cuda.synchronize()
        print(f"[train] fold={test_subject} seed={seed} cuda_prewarm_done", flush=True)

        # DGX Spark quirk #8 (aarch64 / GB10 / PyTorch 2.10+cu128):
        # Flash-SDP and MemEfficient-SDP kernels can deadlock during backward,
        # especially with temporal-backbone models.  Disable them globally here
        # as a belt-and-suspenders guard; the per-forward sdpa_kernel(MATH)
        # context in models.py is the primary fix, but this ensures no other
        # code path (e.g. AMP autocast, custom ops) re-enables them mid-run.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        print(
            f"[train] fold={test_subject} seed={seed} sdp_backends: "
            "flash=OFF mem_efficient=OFF math=ON  (DGX Spark aarch64 quirk)",
            flush=True,
        )

    print(f"[train] fold={test_subject} seed={seed} model_to_device_start", flush=True)
    model = model_obj.to(device)
    print(f"[train] fold={test_subject} seed={seed} model_to_device_done", flush=True)

    print(f"[train] fold={test_subject} seed={seed} build_train_dataset_start", flush=True)
    train_dataset = WindowDataset(
        repository,
        train_records,
        feature_mean,
        feature_std,
        feature_set=feature_set,
        emg_rms_window=emg_rms_window,
    )
    print(f"[train] fold={test_subject} seed={seed} build_train_dataset_done", flush=True)
    print(f"[train] fold={test_subject} seed={seed} build_val_dataset_start", flush=True)
    val_dataset = WindowDataset(
        repository,
        val_records,
        feature_mean,
        feature_std,
        feature_set=feature_set,
        emg_rms_window=emg_rms_window,
    )
    print(f"[train] fold={test_subject} seed={seed} build_val_dataset_done", flush=True)
    print(f"[train] fold={test_subject} seed={seed} build_test_dataset_start", flush=True)
    test_dataset = WindowDataset(
        repository,
        test_records,
        feature_mean,
        feature_std,
        feature_set=feature_set,
        emg_rms_window=emg_rms_window,
    )
    print(f"[train] fold={test_subject} seed={seed} build_test_dataset_done", flush=True)

    sampler = None
    if bool(cfg["train"]["weighted_sampler"]["enabled"]):
        sampler = _build_weighted_sampler(train_records)
        print(f"[train] fold={test_subject} seed={seed} weighted_sampler=enabled", flush=True)
    else:
        print(f"[train] fold={test_subject} seed={seed} weighted_sampler=disabled", flush=True)

    print(f"[train] fold={test_subject} seed={seed} build_train_loader_start", flush=True)
    train_loader = create_dataloader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=(sampler is None),
        sampler=sampler,
    )
    print(f"[train] fold={test_subject} seed={seed} build_train_loader_done", flush=True)
    print(f"[train] fold={test_subject} seed={seed} build_val_loader_start", flush=True)
    val_loader = create_dataloader(
        val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    print(f"[train] fold={test_subject} seed={seed} build_val_loader_done", flush=True)
    print(f"[train] fold={test_subject} seed={seed} build_test_loader_start", flush=True)
    test_loader = create_dataloader(
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    print(f"[train] fold={test_subject} seed={seed} build_test_loader_done", flush=True)

    print(
        f"[train] fold={test_subject} seed={seed} loaders_ready "
        f"train_steps={len(train_loader)} val_steps={len(val_loader)} test_steps={len(test_loader)}",
        flush=True,
    )

    train_labels = np.array([r.label for r in train_records], dtype=np.int32)
    pos = int(np.sum(train_labels == 1))
    neg = int(np.sum(train_labels == 0))
    pos_weight_value = float(neg / max(pos, 1))
    pos_weight = torch.tensor(pos_weight_value, device=device, dtype=torch.float32)
    print(f"[train] fold={test_subject} seed={seed} pos_weight_ready={pos_weight_value:.6f}", flush=True)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    print(f"[train] fold={test_subject} seed={seed} optimizer_ready", flush=True)

    amp_enabled = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp_enabled)
    print(f"[train] fold={test_subject} seed={seed} scaler_ready amp={amp_enabled}", flush=True)

    max_epoch = int(cfg["train"]["max_epoch"])
    early_stop = int(cfg["train"]["early_stop"])
    grad_clip = float(cfg["train"]["grad_clip"])

    best_score = -np.inf
    best_epoch = -1
    best_threshold = float(threshold_base)
    best_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    best_val_df: pd.DataFrame | None = None
    epochs_without_improvement = 0

    history_rows: list[dict[str, float]] = []
    train_start = perf_counter()

    for epoch in range(1, max_epoch + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        print(
            f"[train] fold={test_subject} seed={seed} epoch={epoch}/{max_epoch} start",
            flush=True,
        )

        iterator = tqdm(train_loader, desc=f"fold={test_subject} seed={seed} epoch={epoch}", leave=False)

        for batch_idx, (x, y, _meta) in enumerate(iterator, start=1):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                with torch.autocast(device_type="cuda", enabled=True):
                    logits = model(x)
                    loss = criterion(logits, y)
            else:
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

            if batch_idx == 1:
                print(
                    f"[train] fold={test_subject} seed={seed} epoch={epoch} first_batch_done "
                    f"batch_size={batch_size_actual} loss={float(loss.detach().item()):.6f}",
                    flush=True,
                )

        train_loss = running_loss / max(n_samples, 1)

        val_df_raw = infer_model(
            model,
            val_loader,
            device=device,
            amp=amp_enabled,
            threshold=threshold_base,
        )
        val_threshold, val_metrics = _select_threshold_from_frame(val_df_raw, cfg, default_threshold=threshold_base)
        val_score = float(val_metrics["macro_f1"])

        row = {"epoch": float(epoch), "threshold": float(val_threshold), "train_loss": float(train_loss), **val_metrics}
        history_rows.append(row)

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_threshold = float(val_threshold)
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_df = _apply_threshold(val_df_raw, threshold=best_threshold)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= early_stop:
            break

    print(
        f"[train] fold={test_subject} seed={seed} best_epoch={best_epoch} "
        f"best_macro_f1={float(best_metrics.get('macro_f1', float('nan'))):.6f} "
        f"best_threshold={best_threshold:.3f}",
        flush=True,
    )

    train_seconds = perf_counter() - train_start

    if best_state is None or best_val_df is None:
        raise RuntimeError("No valid model state was saved during training")

    model.load_state_dict(best_state)

    ckpt = {
        "is_majority_baseline": False,
        "model_state_dict": best_state,
        "model_config": model_cfg,
        "seed": seed,
        "fold_subject": test_subject,
        "train_subjects": sorted(train_subject_ids),
        "val_subjects": sorted(val_subject_ids),
        "normalization": {
            "mean": feature_mean.tolist(),
            "std": feature_std.tolist(),
        },
        "feature_config": {
            "feature_set": feature_set,
            "emg_rms_window": int(emg_rms_window),
        },
        "model_input_layout": feature_layout,
        "threshold": float(best_threshold),
        "base_threshold": float(threshold_base),
        "best_epoch": int(best_epoch),
        "best_val_metrics": best_metrics,
        "train_seconds": float(train_seconds),
    }
    ckpt_path = seed_dir / "best.pt"
    torch.save(ckpt, ckpt_path)

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(seed_dir / "history.csv", index=False)
    save_json(best_metrics, seed_dir / "best_val_metrics.json")

    best_val_df.to_csv(seed_dir / "val_predictions.csv", index=False)

    test_df_raw = infer_model(
        model,
        test_loader,
        device=device,
        amp=amp_enabled,
        threshold=best_threshold,
    )
    test_df = _apply_threshold(test_df_raw, threshold=best_threshold)
    test_df.to_csv(seed_dir / "test_predictions.csv", index=False)

    if bool(cfg["train"]["save_train_predictions"]):
        train_loader_eval = create_dataloader(
            train_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            shuffle=False,
        )
        train_df = infer_model(model, train_loader_eval, device=device, amp=amp_enabled, threshold=best_threshold)
        train_df = _apply_threshold(train_df, threshold=best_threshold)
        train_df.to_csv(seed_dir / "train_predictions.csv", index=False)

    return test_df, best_val_df, best_metrics, ckpt_path


def _save_fold_normalization(fold_dir: Path, feature_mean: np.ndarray, feature_std: np.ndarray) -> None:
    np.savez(fold_dir / "normalization.npz", mean=feature_mean, std=feature_std)


def run_train(cfg: dict[str, Any], fold: str) -> Path:
    repository = DataRepository(cfg["data"]["roots"])
    files = repository.discover_files()

    data_cfg = cfg["data"]
    feature_set = str(data_cfg["feature_set"])
    emg_rms_window = int(data_cfg["emg_rms_window"])
    feature_layout = get_feature_layout(feature_set)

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
    print(
        f"[train] run_dir={run_dir} device={device} total_subjects={len(all_subjects)} "
        f"selected_folds={len(fold_subjects)} feature_set={feature_set}",
        flush=True,
    )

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

        print(
            f"[train] fold={test_subject} split_done train={len(train_records)} "
            f"val={len(val_records)} test={len(test_records)}",
            flush=True,
        )

        train_subject_ids = {r.subject_id for r in train_records}
        feature_mean, feature_std = repository.compute_feature_stats(
            train_subject_ids,
            files,
            feature_set=feature_set,
            emg_rms_window=emg_rms_window,
        )
        _save_fold_normalization(fold_dir, feature_mean, feature_std)

        seed_prediction_frames: list[pd.DataFrame] = []
        seed_val_prediction_frames: list[pd.DataFrame] = []

        for seed in cfg["train"]["seeds"]:
            seed = int(seed)
            seed_df, seed_val_df, best_val_metrics, _ckpt_path = _train_one_seed(
                cfg=cfg,
                repository=repository,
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
                feature_set=feature_set,
                emg_rms_window=emg_rms_window,
                feature_layout=feature_layout,
                device=device,
            )
            seed_prediction_frames.append(seed_df)
            seed_val_prediction_frames.append(seed_val_df)
            save_json(best_val_metrics, fold_dir / f"best_val_metrics_seed_{seed}.json")

        threshold_base = float(cfg["train"]["threshold"])
        val_ensemble_df = ensemble_prediction_frames(seed_val_prediction_frames, threshold=threshold_base)
        fold_threshold, val_ensemble_metrics = _select_threshold_from_frame(
            val_ensemble_df,
            cfg,
            default_threshold=threshold_base,
        )
        val_ensemble_df = _apply_threshold(val_ensemble_df, threshold=fold_threshold)
        val_ensemble_df.to_csv(fold_dir / "ensemble_val_predictions.csv", index=False)
        save_json({**val_ensemble_metrics, "threshold": fold_threshold}, fold_dir / "ensemble_val_metrics.json")

        ensemble_df = ensemble_prediction_frames(
            seed_prediction_frames,
            threshold=fold_threshold,
        )
        ensemble_df = _apply_threshold(ensemble_df, threshold=fold_threshold)
        ensemble_df.to_csv(fold_dir / "ensemble_predictions.csv", index=False)

        fold_metrics = metrics_from_prediction_frame(
            ensemble_df,
            threshold=fold_threshold,
            use_existing_pred=True,
        )
        fold_metrics["fold_subject"] = test_subject
        fold_metrics["n_subjects"] = 1.0
        fold_metrics["threshold"] = float(fold_threshold)

        save_json(fold_metrics, fold_dir / "fold_metrics.json")
        fold_metrics_rows.append(fold_metrics)
        all_fold_predictions.append(ensemble_df.assign(fold_subject=test_subject, threshold=fold_threshold))

    fold_metrics_df = pd.DataFrame(fold_metrics_rows)
    fold_metrics_df.to_csv(run_dir / "fold_metrics.csv", index=False)

    all_predictions_df = pd.concat(all_fold_predictions, ignore_index=True)
    all_predictions_df.to_csv(run_dir / "predictions_all_folds.csv", index=False)

    overall_metrics = metrics_from_prediction_frame(
        all_predictions_df,
        threshold=float(cfg["train"]["threshold"]),
        use_existing_pred=True,
    )
    fold_agg = aggregate_fold_metrics([{k: v for k, v in fm.items() if k != "fold_subject"} for fm in fold_metrics_rows])

    summary = {
        "run_dir": str(run_dir),
        "device": str(device),
        "n_folds": len(fold_subjects),
        "subjects": fold_subjects,
        "overall_metrics": overall_metrics,
        "fold_aggregate": fold_agg,
        "feature_config": {
            "feature_set": feature_set,
            "emg_rms_window": int(emg_rms_window),
            "layout": feature_layout,
        },
    }
    save_json(summary, run_dir / "summary.json")

    return run_dir
