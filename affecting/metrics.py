from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class BinaryConfusion:
    tp: int
    tn: int
    fp: int
    fn: int


def _safe_div(num: float, den: float) -> float:
    if den == 0:
        return 0.0
    return float(num / den)


def confusion_from_binary(y_true: np.ndarray, y_pred: np.ndarray) -> BinaryConfusion:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return BinaryConfusion(tp=tp, tn=tn, fp=fp, fn=fn)


def _auc_integral(y: np.ndarray, x: np.ndarray) -> float:
    # NumPy 2.4+ removed np.trapz; prefer np.trapezoid with backward fallback.
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(y, x))
    return float(np.trapz(y, x))


def roc_auc_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = y_true.astype(int)
    if np.unique(y_true).size < 2:
        return float("nan")

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]

    pos = np.sum(y_sorted == 1)
    neg = np.sum(y_sorted == 0)

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)

    tpr = tp / max(pos, 1)
    fpr = fp / max(neg, 1)

    tpr = np.concatenate([[0.0], tpr, [1.0]])
    fpr = np.concatenate([[0.0], fpr, [1.0]])

    return _auc_integral(tpr, fpr)


def pr_auc_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = y_true.astype(int)
    if np.unique(y_true).size < 2:
        return float("nan")

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]

    pos = np.sum(y_sorted == 1)
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(pos, 1)

    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])

    return _auc_integral(precision, recall)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = y_true.astype(int)
    y_prob = y_prob.astype(np.float64)
    y_pred = (y_prob >= threshold).astype(int)
    return compute_binary_metrics_from_pred(y_true=y_true, y_pred=y_pred, y_prob=y_prob)


def compute_binary_metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    y_prob = y_prob.astype(np.float64)

    conf = confusion_from_binary(y_true, y_pred)

    precision_pos = _safe_div(conf.tp, conf.tp + conf.fp)
    recall_pos = _safe_div(conf.tp, conf.tp + conf.fn)
    f1_pos = _safe_div(2 * precision_pos * recall_pos, precision_pos + recall_pos)

    precision_neg = _safe_div(conf.tn, conf.tn + conf.fn)
    recall_neg = _safe_div(conf.tn, conf.tn + conf.fp)
    f1_neg = _safe_div(2 * precision_neg * recall_neg, precision_neg + recall_neg)

    macro_f1 = 0.5 * (f1_pos + f1_neg)
    balanced_acc = 0.5 * (recall_pos + recall_neg)
    accuracy = _safe_div(conf.tp + conf.tn, conf.tp + conf.tn + conf.fp + conf.fn)

    return {
        "n_samples": float(len(y_true)),
        "positive_rate": float(np.mean(y_true == 1)),
        "precision_pos": precision_pos,
        "recall_pos": recall_pos,
        "f1_pos": f1_pos,
        "precision_neg": precision_neg,
        "recall_neg": recall_neg,
        "f1_neg": f1_neg,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "accuracy": accuracy,
        "roc_auc": roc_auc_score_np(y_true, y_prob),
        "pr_auc": pr_auc_score_np(y_true, y_prob),
        "tp": float(conf.tp),
        "tn": float(conf.tn),
        "fp": float(conf.fp),
        "fn": float(conf.fn),
    }


def metrics_from_prediction_frame(
    df: pd.DataFrame,
    threshold: float = 0.5,
    use_existing_pred: bool = False,
) -> dict[str, float]:
    if df.empty:
        raise ValueError("Prediction DataFrame is empty")
    y_true = df["y_true"].to_numpy(dtype=int)
    y_prob = df["prob"].to_numpy(dtype=float)
    if use_existing_pred and "pred" in df.columns:
        y_pred = df["pred"].to_numpy(dtype=int)
        return compute_binary_metrics_from_pred(y_true=y_true, y_pred=y_pred, y_prob=y_prob)
    return compute_binary_metrics(y_true, y_prob, threshold=threshold)


def bootstrap_metric_by_subject(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    n_iters: int,
    seed: int,
) -> tuple[float, float, float]:
    if df.empty:
        raise ValueError("Cannot bootstrap empty DataFrame")

    rng = np.random.default_rng(seed)
    subject_ids = np.array(sorted(df["subject_id"].unique()))

    subject_groups = {sid: g for sid, g in df.groupby("subject_id")}
    values = []

    for _ in range(n_iters):
        sampled = rng.choice(subject_ids, size=len(subject_ids), replace=True)
        sampled_df = pd.concat([subject_groups[s] for s in sampled], ignore_index=True)
        values.append(metric_fn(sampled_df))

    values_arr = np.asarray(values, dtype=np.float64)
    mean = float(np.nanmean(values_arr))
    low = float(np.nanpercentile(values_arr, 2.5))
    high = float(np.nanpercentile(values_arr, 97.5))
    return mean, low, high


def aggregate_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    if not fold_metrics:
        raise ValueError("fold_metrics must not be empty")

    keys = sorted({k for fm in fold_metrics for k in fm.keys()})
    out: dict[str, float] = {}

    for key in keys:
        vals = np.array([fm.get(key, np.nan) for fm in fold_metrics], dtype=np.float64)
        out[f"{key}_mean"] = float(np.nanmean(vals))
        out[f"{key}_std"] = float(np.nanstd(vals, ddof=0))
    return out
