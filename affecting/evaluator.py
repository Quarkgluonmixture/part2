from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data import DataRepository, WindowDataset, build_window_records, split_train_test_records
from .engine import create_dataloader, infer_model
from .metrics import bootstrap_metric_by_subject, compute_binary_metrics, metrics_from_prediction_frame
from .models import MajorityBaseline, build_model
from .utils import ensure_dir, load_json, resolve_device, save_json


def _resolve_run_dir(checkpoint: str, output_dir: str) -> Path:
    if checkpoint == "auto":
        root = Path(output_dir)
        candidates = [p for p in root.iterdir() if p.is_dir() and (p / "effective_config.yaml").exists()]
        if not candidates:
            raise FileNotFoundError(f"No runs found under {root}")
        return max(candidates, key=lambda p: p.stat().st_mtime)

    path = Path(checkpoint)
    if path.is_dir():
        return path
    raise ValueError("evaluate --checkpoint expects a run directory or 'auto'")


def _load_predictions_from_run(run_dir: Path) -> pd.DataFrame:
    full_path = run_dir / "predictions_all_folds.csv"
    if full_path.exists():
        return pd.read_csv(full_path)

    fold_files = sorted(run_dir.glob("fold_*/ensemble_predictions.csv"))
    if not fold_files:
        raise FileNotFoundError(f"No ensemble predictions found in {run_dir}")

    frames = []
    for fp in fold_files:
        fold_subject = fp.parent.name.replace("fold_", "")
        df = pd.read_csv(fp)
        if "fold_subject" not in df.columns:
            df["fold_subject"] = fold_subject
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(full_path, index=False)
    return out


def _group_metrics(df: pd.DataFrame, group_col: str, threshold: float) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for group_val, part in df.groupby(group_col):
        metrics = metrics_from_prediction_frame(part, threshold=threshold)
        row = {group_col: group_val, "n_windows": len(part), **metrics}
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_col).reset_index(drop=True)


def _build_bootstrap_ci(df: pd.DataFrame, cfg: dict[str, Any], threshold: float) -> dict[str, dict[str, float]]:
    metrics_to_ci = ["macro_f1", "f1_pos", "precision_pos", "recall_pos", "balanced_accuracy", "roc_auc", "pr_auc"]
    ci_out: dict[str, dict[str, float]] = {}

    for metric_name in metrics_to_ci:
        def _metric_fn(sampled_df: pd.DataFrame, name: str = metric_name) -> float:
            m = metrics_from_prediction_frame(sampled_df, threshold=threshold)
            return float(m[name])

        mean, low, high = bootstrap_metric_by_subject(
            df,
            _metric_fn,
            n_iters=int(cfg["evaluate"]["bootstrap_iters"]),
            seed=int(cfg["evaluate"]["bootstrap_seed"]),
        )
        ci_out[metric_name] = {"mean": mean, "ci95_low": low, "ci95_high": high}

    return ci_out


def _select_error_cases(df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    df = df.copy()
    fp = df[(df["y_true"] == 0) & (df["pred"] == 1)].sort_values("prob", ascending=False)
    fn = df[(df["y_true"] == 1) & (df["pred"] == 0)].sort_values("prob", ascending=True)

    half = max(top_k // 2, 1)
    selected = pd.concat([fp.head(half), fn.head(half)], ignore_index=True)
    return selected


def _plot_error_cases(
    repository: DataRepository,
    predictions: pd.DataFrame,
    top_k: int,
    out_dir: Path,
) -> None:
    if top_k <= 0:
        return

    error_dir = ensure_dir(out_dir / "error_cases")
    selected = _select_error_cases(predictions, top_k=top_k)
    if selected.empty:
        return

    for idx, row in selected.iterrows():
        file_name = str(row["file_name"])
        file_probs = predictions[predictions["file_name"] == file_name].sort_values("window_start")

        try:
            file_meta = repository.get_file_meta(file_name)
        except KeyError:
            continue

        arr = repository.load_array(file_meta.path)
        s = int(row["window_start"])
        e = int(row["window_end"])
        segment = arr[s:e, :70]

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)

        x1 = file_probs["window_start"].to_numpy()
        y1 = file_probs["prob"].to_numpy()
        axes[0].plot(x1, y1, linewidth=1.5)
        axes[0].axvspan(s, e, color="red", alpha=0.2)
        axes[0].set_title(f"Probability Curve: {file_name}")
        axes[0].set_xlabel("Window Start")
        axes[0].set_ylabel("P(protective)")

        t = np.arange(segment.shape[0])
        axes[1].plot(t, segment[:, 0], label="X_joint1", linewidth=1.0)
        axes[1].plot(t, segment[:, 22], label="Y_joint1", linewidth=1.0)
        axes[1].plot(t, segment[:, 44], label="Z_joint1", linewidth=1.0)
        axes[1].plot(t, segment[:, 66], label="EMG_1", linewidth=1.0)
        axes[1].set_title(
            f"Raw Segment [{s}, {e}) | true={int(row['y_true'])} pred={int(row['pred'])} prob={float(row['prob']):.3f}"
        )
        axes[1].set_xlabel("Frame Offset")
        axes[1].legend(loc="upper right")

        fig_path = error_dir / f"error_{idx:03d}_{file_name.replace('.mat', '')}_{s}_{e}.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)


def _write_markdown_report(
    run_dir: Path,
    overall_metrics: dict[str, float],
    bootstrap_ci: dict[str, dict[str, float]],
    subject_type_df: pd.DataFrame,
    activity_df: pd.DataFrame,
) -> None:
    def _table(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No rows_"
        header = "| " + " | ".join(df.columns.astype(str).tolist()) + " |"
        sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
        rows = []
        for _, r in df.iterrows():
            row = "| " + " | ".join(str(v) for v in r.tolist()) + " |"
            rows.append(row)
        return "\n".join([header, sep, *rows])

    lines = []
    lines.append("# Evaluation Report")
    lines.append("")
    lines.append(f"Run directory: `{run_dir}`")
    lines.append("")
    lines.append("## Overall Metrics")
    for key, value in overall_metrics.items():
        if isinstance(value, float):
            lines.append(f"- {key}: {value:.6f}")
        else:
            lines.append(f"- {key}: {value}")

    lines.append("")
    lines.append("## Subject-Bootstrap 95% CI")
    for key, ci in bootstrap_ci.items():
        lines.append(
            f"- {key}: mean={ci['mean']:.6f}, 95% CI [{ci['ci95_low']:.6f}, {ci['ci95_high']:.6f}]"
        )

    lines.append("")
    lines.append("## Subject-Type Breakdown")
    lines.append(_table(subject_type_df))

    lines.append("")
    lines.append("## Activity Breakdown")
    lines.append(_table(activity_df))

    (run_dir / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_run(cfg: dict[str, Any], checkpoint: str) -> Path:
    run_dir = _resolve_run_dir(checkpoint, cfg["train"]["output_dir"])
    predictions = _load_predictions_from_run(run_dir)

    threshold = float(cfg["evaluate"]["threshold"])

    overall_metrics = metrics_from_prediction_frame(predictions, threshold=threshold)
    subject_type_df = _group_metrics(predictions, "subject_type", threshold=threshold)
    activity_df = _group_metrics(predictions, "activity", threshold=threshold)
    bootstrap_ci = _build_bootstrap_ci(predictions, cfg, threshold=threshold)

    subject_type_df.to_csv(run_dir / "metrics_by_subject_type.csv", index=False)
    activity_df.to_csv(run_dir / "metrics_by_activity.csv", index=False)

    summary = {
        "run_dir": str(run_dir),
        "overall_metrics": overall_metrics,
        "bootstrap_ci": bootstrap_ci,
    }
    save_json(summary, run_dir / "evaluation_summary.json")

    repository = DataRepository(cfg["data"]["roots"])
    repository.discover_files()
    _plot_error_cases(
        repository,
        predictions,
        top_k=int(cfg["evaluate"]["top_error_plots"]),
        out_dir=run_dir,
    )

    _write_markdown_report(run_dir, overall_metrics, bootstrap_ci, subject_type_df, activity_df)
    return run_dir


def evaluate_single_checkpoint(cfg: dict[str, Any], checkpoint_path: str) -> Path:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu")
    if "fold_subject" not in ckpt:
        raise ValueError("Checkpoint missing fold_subject metadata")

    test_subject = str(ckpt["fold_subject"])

    repository = DataRepository(cfg["data"]["roots"])
    files = repository.discover_files()
    records = build_window_records(
        repository=repository,
        files=files,
        window_size=int(cfg["window"]["size"]),
        stride=int(cfg["window"]["stride"]),
        label_ratio=float(cfg["window"]["label_ratio"]),
        inference=False,
    )
    _train_records, test_records = split_train_test_records(records, test_subject)

    mean = np.asarray(ckpt["normalization"]["mean"], dtype=np.float32)
    std = np.asarray(ckpt["normalization"]["std"], dtype=np.float32)

    threshold = float(ckpt.get("threshold", cfg["evaluate"]["threshold"]))

    if ckpt.get("is_majority_baseline", False):
        model = MajorityBaseline(float(ckpt["positive_probability"]))
        probs = model.predict_prob(len(test_records)).numpy()
        df = pd.DataFrame(
            {
                "subject_id": [r.subject_id for r in test_records],
                "subject_type": [r.subject_type for r in test_records],
                "file_name": [r.file_name for r in test_records],
                "window_start": [r.window_start for r in test_records],
                "window_end": [r.window_end for r in test_records],
                "activity": [r.activity for r in test_records],
                "y_true": [r.label for r in test_records],
                "prob": probs,
            }
        )
        df["pred"] = (df["prob"] >= threshold).astype(int)
    else:
        model = build_model(ckpt["model_config"])
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Expected torch model in non-baseline checkpoint")
        model.load_state_dict(ckpt["model_state_dict"])

        device = resolve_device(cfg["train"]["device"])
        model = model.to(device)

        dataset = WindowDataset(repository, test_records, mean, std)
        dataloader = create_dataloader(
            dataset,
            batch_size=int(cfg["train"]["batch_size"]),
            num_workers=int(cfg["train"]["num_workers"]),
            pin_memory=bool(cfg["train"]["pin_memory"]),
            shuffle=False,
        )
        df = infer_model(
            model,
            dataloader,
            device=device,
            amp=bool(cfg["train"]["amp"]) and device.type == "cuda",
            threshold=threshold,
        )

    metrics = metrics_from_prediction_frame(df, threshold=threshold)

    out_dir = ensure_dir(path.parent / "single_checkpoint_eval")
    df.to_csv(out_dir / "predictions.csv", index=False)
    save_json(metrics, out_dir / "metrics.json")

    return out_dir


def run_evaluate(cfg: dict[str, Any], checkpoint: str) -> Path:
    path = Path(checkpoint)
    if checkpoint == "auto" or path.is_dir():
        return evaluate_run(cfg, checkpoint=checkpoint)
    if path.is_file():
        return evaluate_single_checkpoint(cfg, checkpoint)
    raise FileNotFoundError(f"Checkpoint path not found: {checkpoint}")
