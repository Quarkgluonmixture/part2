#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.backends.backend_pdf import PdfPages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build final Part 2 submission package from existing outputs."
    )
    parser.add_argument(
        "--output-dir",
        default="reports/final_submission",
        help="Output directory for the final submission package.",
    )
    parser.add_argument(
        "--primary-run",
        default="outputs/dgx_main_dual_branch_v2",
        help="Primary run directory used as the headline result.",
    )
    parser.add_argument(
        "--fusion-runs",
        default="outputs/dgx_fusion_early_final,outputs/dgx_fusion_middle_final,outputs/dgx_fusion_late_final",
        help="Comma-separated run directories for early/middle/late fusion.",
    )
    parser.add_argument(
        "--baseline-summary",
        default="outputs/stageB_summary.csv",
        help="CSV summary for baselines and ablations.",
    )
    parser.add_argument(
        "--distinction-summary",
        default="outputs/distinction_pack_summary.csv",
        help="Combined stageA + stageB summary CSV.",
    )
    parser.add_argument(
        "--stagec-screen",
        default="outputs/stageC_screen_summary.csv",
        help="Stage C screen summary CSV.",
    )
    parser.add_argument(
        "--stagec-rescue",
        default="outputs/stageC_rescue_summary.csv",
        help="Stage C rescue summary CSV.",
    )
    parser.add_argument(
        "--optimization-summary",
        default="outputs/stageD_candidate_summary.csv",
        help="CSV summary for Stage D candidate optimization (optional).",
    )
    parser.add_argument(
        "--primary-metrics-source",
        default="auto",
        help="Run directory used for headline metrics. Use 'auto' to reuse --primary-run.",
    )
    parser.add_argument(
        "--language",
        default="en",
        choices=["en"],
        help="Report language.",
    )
    return parser.parse_args()


def resolve_path(repo_root: Path, path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (repo_root / path).resolve()


def require_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def require_dir(path: Path) -> None:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Required directory not found: {path}")


def read_optional_csv(path: Path, name: str) -> pd.DataFrame:
    if path.exists() and path.is_file():
        return pd.read_csv(path)
    print(f"[warn] Optional CSV not found for {name}: {path}")
    return pd.DataFrame()


def read_json(path: Path) -> dict[str, Any]:
    require_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_yaml(path: Path) -> dict[str, Any]:
    require_file(path)
    obj = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(obj, dict):
        raise TypeError(f"Expected YAML dict in: {path}")
    return obj


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return float(value)


def format_value(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return "NA"
        return f"{float(value):.{digits}f}"
    return str(value)


def sanitize_label(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    out = text.strip()
    out = out.replace("dgx_", "")
    out = out.replace("Distinction", "Part2")
    out = out.replace("distinction", "part2")
    return out


def sanitize_dataframe_labels(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = out[col].map(sanitize_label)
    return out


def sanitize_text_blob(text: str) -> str:
    out = text
    out = out.replace("dgx_", "")
    out = out.replace("Distinction", "Part2")
    out = out.replace("distinction", "part2")
    return out


def short_variant_name(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    mapping = {
        "early_fusion_temporal": "E",
        "middle_fusion_dual_branch": "M",
        "late_fusion_dual_head": "L",
        "early": "E",
        "middle": "M",
        "late": "L",
    }
    return mapping.get(text, text)


def short_source_name(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    mapping = {
        "stageA_summary.csv": "A",
        "stageB_summary.csv": "B",
    }
    return mapping.get(text, text)


def short_run_name(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    t = text.strip()
    mapping = {
        "main_dual_branch_v2": "MAIN",
        "fusion_early_final": "F_E",
        "fusion_middle_final": "F_M",
        "fusion_late_final": "F_L",
        "stageB_ablation_no_emg": "AB_noEMG",
        "stageB_ablation_no_overlap": "AB_noOV",
        "stageB_baseline_single_branch": "B_TCN",
        "stageB_baseline_majority": "B_MAJ",
    }
    if t in mapping:
        return mapping[t]

    if t.startswith("stageA_"):
        # stageA_<variant>_<preset>
        body = t[len("stageA_") :]
        if body.endswith("_a") or body.endswith("_b"):
            preset = body[-1].upper()
            variant = body[:-2]
            return f"A_{short_variant_name(variant)}_{preset}"
        return "A"

    if t.startswith("stageC_screen_"):
        # stageC_screen_<variant>_lrXYZ
        body = t[len("stageC_screen_") :]
        if "_lr" in body:
            left, lr = body.split("_lr", 1)
            return f"CS{short_variant_name(left)}{lr}"
        return "CS"

    if t.startswith("stageC_rescue_"):
        # stageC_rescue_<variant>_lrXYZ_s43_44
        body = t[len("stageC_rescue_") :]
        if "_lr" in body:
            left, right = body.split("_lr", 1)
            lr = right.split("_", 1)[0]
            return f"CR{short_variant_name(left)}{lr}"
        return "CR"
    if t.startswith("stageD_early_lr"):
        return "D_" + t.replace("stageD_", "")
    if t == "fusion_early_ext_s42_46":
        return "F_E_EXT"
    if t == "fusion_middle_ext_s42_46":
        return "F_M_EXT"
    return t


def safe_get_float(cfg: dict[str, Any], keys: list[str], default: float) -> float:
    cur: Any = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


def safe_get_str(cfg: dict[str, Any], keys: list[str], default: str) -> str:
    cur: Any = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    if isinstance(cur, str):
        return cur
    return default


def build_feature_section(primary_effective_cfg: dict[str, Any]) -> tuple[str, str]:
    feature_set = safe_get_str(primary_effective_cfg, ["data", "feature_set"], "raw")
    emg_rms_window = int(safe_get_float(primary_effective_cfg, ["data", "emg_rms_window"], 9))

    intro = [
        "## 2. Feature Engineering and Rationale",
        f"Feature set from primary effective config: `{feature_set}`.",
        "",
    ]
    if feature_set == "engineered":
        body = [
            "The primary run uses engineered features built from columns 1-70 only (leakage-safe).",
            "",
            "- Raw channels: original MoCap (66) + sEMG (4).",
            "- Velocity (MoCap): `v_t = x_t - x_{t-1}`.",
            "- Acceleration (MoCap): `a_t = v_t - v_{t-1}`.",
            f"- EMG RMS envelope (window `w={emg_rms_window}`): `r_t = sqrt((1/w) * sum_(i=0)^(w-1) e_(t-i)^2)`.",
            "",
            "Design rationale with citations:",
            "- Multimodal protective-behavior cues follow the EmoPain evidence in [1].",
            "- Transformer temporal attention supports long-range dependencies in sequence windows [2].",
            "- PR-centric and class-aware reporting is emphasized for imbalance [4], with complementary caution around single-metric interpretation [5].",
        ]
    else:
        body = [
            "The primary run uses raw channels only (no velocity/acceleration/RMS augmentation).",
            "",
            "- Raw channels: MoCap (66) + sEMG (4) from columns 1-70.",
            "- No engineered derivatives are injected in this primary result.",
            "",
            "Design rationale with citations:",
            "- The binary protective task setup and multimodal relevance are grounded in [1].",
            "- Sequence-modeling choices still follow temporal modeling evidence in [2] and [3].",
            "- Imbalance-sensitive evaluation remains guided by [4] and [5].",
        ]

    return "\n".join(intro + body), feature_set


def dataframe_to_markdown(df: pd.DataFrame, digits: int = 6, max_rows: int | None = None) -> str:
    if max_rows is not None:
        view = df.head(max_rows).copy()
    else:
        view = df.copy()
    if view.empty:
        return "_No data_"
    headers = list(view.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in view.iterrows():
        cells = [format_value(row[h], digits=digits) for h in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pick_patient_metrics(primary_run: Path, primary_eval: dict[str, Any]) -> dict[str, Any]:
    if "patient_only_metrics" in primary_eval:
        return dict(primary_eval["patient_only_metrics"])

    patient_json = primary_run / "metrics_patient_only.json"
    if patient_json.exists():
        return read_json(patient_json)

    subject_type_csv = primary_run / "metrics_by_subject_type.csv"
    require_file(subject_type_csv)
    st_df = pd.read_csv(subject_type_csv)
    row = st_df[st_df["subject_type"] == "P"]
    if row.empty:
        raise RuntimeError("Could not find subject_type == 'P' in metrics_by_subject_type.csv")
    out = row.iloc[0].to_dict()
    return out


def collect_primary_fold_failures(primary_run: Path) -> list[str]:
    fold_csv = primary_run / "fold_metrics.csv"
    require_file(fold_csv)
    fold_df = pd.read_csv(fold_csv)
    fold_df["fold_subject"] = fold_df["fold_subject"].astype(str)
    fold_df["f1_pos"] = pd.to_numeric(fold_df["f1_pos"], errors="coerce")
    patient_df = fold_df[fold_df["fold_subject"].str.startswith("P", na=False)]
    zero_df = patient_df[patient_df["f1_pos"].fillna(0.0) <= 1e-12]
    return sorted(zero_df["fold_subject"].astype(str).tolist())


def confusion_stats(df: pd.DataFrame) -> dict[str, float]:
    y_true = df["y_true"].astype(int).to_numpy()
    y_pred = df["pred"].astype(int).to_numpy()
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_pos = (
        (2.0 * precision_pos * recall_pos / (precision_pos + recall_pos))
        if (precision_pos + recall_pos) > 0
        else 0.0
    )
    precision_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_neg = (
        (2.0 * precision_neg * recall_neg / (precision_neg + recall_neg))
        if (precision_neg + recall_neg) > 0
        else 0.0
    )
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    balanced_accuracy = 0.5 * (recall_pos + recall_neg)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    positive_rate = (tp + fn) / max(tp + tn + fp + fn, 1)
    return {
        "n_samples": float(tp + tn + fp + fn),
        "positive_rate": positive_rate,
        "precision_pos": precision_pos,
        "recall_pos": recall_pos,
        "f1_pos": f1_pos,
        "precision_neg": precision_neg,
        "recall_neg": recall_neg,
        "f1_neg": f1_neg,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "accuracy": accuracy,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def plot_confusion_matrix(row: dict[str, Any], title: str, out_path: Path) -> None:
    matrix = np.array(
        [[row["tn"], row["fp"]], [row["fn"], row["tp"]]],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], ["True 0", "True 1"])
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_confusions(
    primary_run: Path,
    tables_dir: Path,
    figures_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred_fp = primary_run / "predictions_all_folds.csv"
    require_file(pred_fp)
    pred_df = pd.read_csv(pred_fp)
    for col in ("y_true", "pred"):
        pred_df[col] = pd.to_numeric(pred_df[col], errors="coerce").fillna(0).astype(int)
    pred_df["subject_type"] = pred_df["subject_type"].astype(str)
    pred_df["fold_subject"] = pred_df["fold_subject"].astype(str)

    overall_row = confusion_stats(pred_df)
    overall_row["group_type"] = "overall"
    overall_row["group"] = "all"
    overall_df = pd.DataFrame([overall_row])
    overall_df.to_csv(tables_dir / "confusion_overall.csv", index=False)
    plot_confusion_matrix(overall_row, "Overall Confusion Matrix", figures_dir / "confusion_overall.png")

    st_rows: list[dict[str, Any]] = []
    for st in sorted(pred_df["subject_type"].unique().tolist()):
        row = confusion_stats(pred_df[pred_df["subject_type"] == st])
        row["group_type"] = "subject_type"
        row["group"] = st
        st_rows.append(row)
        plot_confusion_matrix(row, f"Subject Type = {st}", figures_dir / f"confusion_subject_type_{st}.png")
    st_df = pd.DataFrame(st_rows)
    st_df.to_csv(tables_dir / "confusion_subject_type.csv", index=False)

    fold_rows: list[dict[str, Any]] = []
    for fold_id in sorted(pred_df["fold_subject"].unique().tolist()):
        row = confusion_stats(pred_df[pred_df["fold_subject"] == fold_id])
        row["group_type"] = "fold"
        row["group"] = fold_id
        fold_rows.append(row)
        plot_confusion_matrix(row, f"Fold = {fold_id}", figures_dir / f"confusion_fold_{fold_id}.png")
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(tables_dir / "confusion_per_fold.csv", index=False)

    return overall_df, st_df, fold_df


def build_controlled_group_table(
    confusion_overall_df: pd.DataFrame,
    confusion_subject_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if not confusion_overall_df.empty:
        all_row = confusion_overall_df.iloc[0].to_dict()
        all_row["cohort"] = "all"
        rows.append(all_row)

    if not confusion_subject_df.empty:
        for cohort in ("C", "P"):
            part = confusion_subject_df[confusion_subject_df["group"].astype(str) == cohort]
            if part.empty:
                continue
            row = part.iloc[0].to_dict()
            row["cohort"] = cohort
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    numeric_cols = [
        "n_samples",
        "positive_rate",
        "precision_pos",
        "recall_pos",
        "f1_pos",
        "macro_f1",
        "accuracy",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    all_part = out[out["cohort"] == "all"]
    if not all_part.empty:
        all_row = all_part.iloc[0]
        for metric in ("f1_pos", "macro_f1", "recall_pos", "accuracy"):
            if metric in out.columns:
                out[f"delta_{metric}_vs_all"] = out[metric] - float(all_row.get(metric, np.nan))

    order = {"all": 0, "C": 1, "P": 2}
    out["_ord"] = out["cohort"].map(order).fillna(99)
    out = out.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    return out


def load_run_metrics(run_dir: Path) -> dict[str, Any]:
    eval_summary = read_json(run_dir / "evaluation_summary.json")
    metrics = dict(eval_summary["overall_metrics"])
    if "patient_only_metrics" in eval_summary:
        patient = dict(eval_summary["patient_only_metrics"])
    else:
        patient_json = run_dir / "metrics_patient_only.json"
        if patient_json.exists():
            patient = read_json(patient_json)
        else:
            st = pd.read_csv(run_dir / "metrics_by_subject_type.csv")
            row = st[st["subject_type"] == "P"].iloc[0].to_dict()
            patient = row
    return {
        "run_name": run_dir.name,
        "overall_macro_f1": to_float(metrics.get("macro_f1")),
        "overall_f1_pos": to_float(metrics.get("f1_pos")),
        "patient_macro_f1": to_float(patient.get("macro_f1")),
        "patient_f1_pos": to_float(patient.get("f1_pos")),
        "patient_recall_pos": to_float(patient.get("recall_pos")),
    }


def write_reproduce_commands(
    out_fp: Path,
    output_dir: Path,
    primary_run: Path,
    optimization_summary: Path | None,
) -> None:
    pkg_cmd = (
        f"./.venv/bin/python scripts/build_final_submission.py "
        f"--output-dir {output_dir} "
        f"--primary-run {primary_run} "
        f"--primary-metrics-source auto"
    )
    if optimization_summary is not None:
        pkg_cmd += f" --optimization-summary {optimization_summary}"

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "cd /home/jiaming/workspace/part2",
        "# Training command (selected primary run, exact effective config snapshot)",
        f"./.venv/bin/python main.py train --config {primary_run / 'effective_config.yaml'} --fold all",
        "# Evaluation command (selected primary run)",
        f"./.venv/bin/python main.py evaluate --config {primary_run / 'effective_config.yaml'} --checkpoint {primary_run}",
        "# Rebuild submission package",
        pkg_cmd,
    ]
    out_fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_fp.chmod(0o755)


def write_source_refs(out_fp: Path, refs: list[str]) -> None:
    unique: list[str] = []
    for ref in refs:
        ref_text = str(ref).strip()
        if ref_text and ref_text not in unique:
            unique.append(ref_text)
    out_fp.write_text("\n".join(unique) + "\n", encoding="utf-8")


def markdown_to_pdf_fallback(md_fp: Path, pdf_fp: Path) -> str:
    text = md_fp.read_text(encoding="utf-8")
    plain_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.replace("`", "").replace("**", "").replace("*", "")
        if line.startswith("#"):
            line = line.lstrip("# ").strip().upper()
        if line.startswith("|"):
            line = line.replace("|", " | ").strip()
        if not line:
            plain_lines.append("")
            continue
        wrapped = textwrap.wrap(line, width=110) or [""]
        plain_lines.extend(wrapped)

    lines_per_page = 56
    total_pages = max(1, math.ceil(len(plain_lines) / lines_per_page))
    with PdfPages(pdf_fp) as pdf:
        for page_idx in range(total_pages):
            start = page_idx * lines_per_page
            end = min((page_idx + 1) * lines_per_page, len(plain_lines))
            page_lines = plain_lines[start:end]
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(
                0.05,
                0.97,
                "\n".join(page_lines),
                va="top",
                ha="left",
                family="monospace",
                fontsize=8,
            )
            fig.text(
                0.95,
                0.02,
                f"Page {page_idx + 1}/{total_pages}",
                ha="right",
                va="bottom",
                fontsize=8,
            )
            pdf.savefig(fig)
            plt.close(fig)
    return "matplotlib_fallback"


def render_pdf(md_fp: Path, pdf_fp: Path) -> str:
    pandoc = shutil.which("pandoc")
    if pandoc:
        pdf_engine = None
        for engine in ("xelatex", "lualatex", "pdflatex"):
            if shutil.which(engine):
                pdf_engine = engine
                break
        try:
            cmd = [
                pandoc,
                str(md_fp),
                "--from=markdown+pipe_tables+grid_tables",
                "--standalone",
                "--wrap=none",
                "--variable",
                "geometry:margin=1in",
                "--variable",
                "fontsize=10pt",
                "-o",
                str(pdf_fp),
            ]
            if pdf_engine:
                cmd.extend(["--pdf-engine", pdf_engine])
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
            )
            return "pandoc"
        except subprocess.CalledProcessError:
            pass
    return markdown_to_pdf_fallback(md_fp, pdf_fp)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(output_dir: Path) -> None:
    manifest_path = output_dir / "artifacts_manifest.json"
    files: list[dict[str, Any]] = []
    for fp in sorted(output_dir.rglob("*")):
        if not fp.is_file():
            continue
        if fp == manifest_path:
            continue
        rel = fp.relative_to(output_dir)
        files.append(
            {
                "path": str(rel),
                "size_bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
            }
        )
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "files": files,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_report(
    out_fp: Path,
    primary_run: Path,
    primary_metrics_run: Path,
    primary_effective_cfg: dict[str, Any],
    primary_overall: dict[str, Any],
    primary_patient: dict[str, Any],
    bootstrap_ci: dict[str, Any],
    patient_zero_folds: list[str],
    fusion_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    stageab_df: pd.DataFrame,
    stagec_screen_df: pd.DataFrame,
    stagec_rescue_df: pd.DataFrame,
    confusion_overall_df: pd.DataFrame,
    confusion_subject_df: pd.DataFrame,
    controlled_group_df: pd.DataFrame,
    activity_df: pd.DataFrame,
    optimization_df: pd.DataFrame,
    error_case_paths: list[str],
) -> None:
    ci_df = pd.DataFrame(
        [
            {
                "metric": metric,
                "mean": to_float(ci_obj.get("mean")),
                "ci95_low": to_float(ci_obj.get("ci95_low")),
                "ci95_high": to_float(ci_obj.get("ci95_high")),
            }
            for metric, ci_obj in bootstrap_ci.items()
        ]
    )

    main_metric_keys = [
        ("n_samples", "n"),
        ("positive_rate", "posR"),
        ("macro_f1", "mF1"),
        ("f1_pos", "F1+"),
        ("precision_pos", "Prec+"),
        ("recall_pos", "Rec+"),
        ("balanced_accuracy", "BAcc"),
        ("pr_auc", "PRAUC"),
        ("roc_auc", "ROCAUC"),
    ]
    overall_table = pd.DataFrame(
        [
            {"metric": short_name, "value": to_float(primary_overall.get(raw_name))}
            for raw_name, short_name in main_metric_keys
            if raw_name in primary_overall
        ]
    )
    patient_table = pd.DataFrame(
        [
            {"metric": short_name, "value": to_float(primary_patient.get(raw_name))}
            for raw_name, short_name in main_metric_keys
            if raw_name in primary_patient
        ]
    )
    ci_df = ci_df.copy()
    ci_df["metric"] = ci_df["metric"].map(
        {
            "macro_f1": "mF1",
            "f1_pos": "F1+",
            "precision_pos": "Prec+",
            "recall_pos": "Rec+",
            "balanced_accuracy": "BAcc",
            "roc_auc": "ROCAUC",
            "pr_auc": "PRAUC",
        }
    ).fillna(ci_df["metric"])

    model_variant = safe_get_str(primary_effective_cfg, ["model", "variant"], "unknown")
    window_size = int(safe_get_float(primary_effective_cfg, ["window", "size"], 180))
    window_stride = int(safe_get_float(primary_effective_cfg, ["window", "stride"], 45))
    label_ratio = safe_get_float(primary_effective_cfg, ["window", "label_ratio"], 0.1)
    feature_md, primary_feature_set = build_feature_section(primary_effective_cfg)
    metric_source_note = (
        "Primary metrics source: same as primary run."
        if primary_metrics_run.resolve() == primary_run.resolve()
        else f"Primary metrics source override: `{primary_metrics_run}`."
    )

    objective_md = f"""# Part 2 Final Submission Report

## 1. Objective and Setup
This project targets binary protective-behavior recognition on EmoPain using strict LOSO evaluation.

- Task: classify protective (`1`) vs non-protective (`0`) windows (label from column 73).
- Inputs: columns 1-70 only (MoCap + sEMG), with leakage guard excluding label columns.
- Windowing: size = {window_size}, stride = {window_stride}, label ratio = {label_ratio:.2f}.
- Validation protocol: strict LOSO by subject, with `N/D` files held out together.
- Primary model variant from effective config: `{model_variant}`.
- Primary run used for headline package: `{primary_run}`.
- {metric_source_note}
"""

    optimization_md = "## 3. Optimization Protocol and Candidate Selection\n_No Stage D summary provided._"
    if not optimization_df.empty:
        opt_cols = [
            "run_name",
            "variant",
            "feature_set",
            "overall_macro_f1",
            "overall_f1_pos",
            "patient_f1_pos",
            "patient_recall_pos",
            "patient_zero_f1_fold_count",
        ]
        view_cols = [c for c in opt_cols if c in optimization_df.columns]
        if view_cols:
            opt_view = optimization_df[view_cols].copy()
            if "run_name" in opt_view.columns:
                opt_view["run_name"] = opt_view["run_name"].map(lambda x: short_run_name(sanitize_label(x)))
            if "variant" in opt_view.columns:
                opt_view["variant"] = opt_view["variant"].map(short_variant_name)
            opt_view = opt_view.rename(
                columns={
                    "run_name": "model",
                    "variant": "f",
                    "feature_set": "feature_set",
                    "overall_macro_f1": "mF1",
                    "overall_f1_pos": "F1+",
                    "patient_f1_pos": "P_F1+",
                    "patient_recall_pos": "P_Rec+",
                    "patient_zero_f1_fold_count": "P_zero",
                }
            )
            optimization_md = f"""
## 3. Optimization Protocol and Candidate Selection
Selection priority (lexicographic):
1) minimize `patient_zero_f1_fold_count`,
2) maximize `patient_f1_pos`,
3) maximize `overall_macro_f1`,
4) break ties by preferring early fusion.

{dataframe_to_markdown(opt_view, digits=6, max_rows=30)}
"""

    main_md = f"""
## 4. Main Results (Primary Run)

### Overall Metrics
{dataframe_to_markdown(overall_table, digits=6)}

### Patient-Only Metrics
{dataframe_to_markdown(patient_table, digits=6)}

### Subject Bootstrap 95% CI
{dataframe_to_markdown(ci_df, digits=6)}
"""

    fusion_table = pd.DataFrame()
    if not fusion_df.empty:
        fusion_cols = [c for c in ["run_name", "overall_macro_f1", "overall_f1_pos", "patient_f1_pos", "patient_recall_pos"] if c in fusion_df.columns]
        if fusion_cols:
            fusion_table = fusion_df[fusion_cols].copy()
            fusion_table["run_name"] = fusion_table["run_name"].map(short_run_name)
            fusion_table = fusion_table.rename(
                columns={
                    "run_name": "model",
                    "overall_macro_f1": "mF1",
                    "overall_f1_pos": "F1+",
                    "patient_f1_pos": "P_F1+",
                    "patient_recall_pos": "P_Rec+",
                }
            )
    fusion_md = f"""
## 5. Fusion Comparison (Early/Middle/Late)
{dataframe_to_markdown(fusion_table, digits=6)}

Interpretation:

- Three fusion levels were implemented and evaluated as required by the rubric.
- Architecture rationale ties to multimodal pain-protective modeling [1], Transformer sequence modeling [2], and temporal convolutional baseline evidence [3].
"""

    baseline_table = pd.DataFrame()
    if not baseline_df.empty:
        baseline_cols = [c for c in ["run_name", "overall_macro_f1", "overall_f1_pos", "patient_f1_pos", "patient_recall_pos"] if c in baseline_df.columns]
        if baseline_cols:
            baseline_table = baseline_df[baseline_cols].copy()
            baseline_table["run_name"] = baseline_table["run_name"].map(short_run_name)
            baseline_table = baseline_table.rename(
                columns={
                    "run_name": "model",
                    "overall_macro_f1": "mF1",
                    "overall_f1_pos": "F1+",
                    "patient_f1_pos": "P_F1+",
                    "patient_recall_pos": "P_Rec+",
                }
            )
    baseline_md = f"""
## 6. Baselines and Ablations
{dataframe_to_markdown(baseline_table, digits=6)}
"""

    zero_fold_text = ", ".join(patient_zero_folds) if patient_zero_folds else "None"
    conf_overall_view = confusion_overall_df[
        [c for c in ["group", "tp", "tn", "fp", "fn", "f1_pos", "macro_f1", "accuracy"] if c in confusion_overall_df.columns]
    ]
    conf_subject_view = confusion_subject_df[
        [c for c in ["group", "tp", "tn", "fp", "fn", "f1_pos", "macro_f1", "accuracy"] if c in confusion_subject_df.columns]
    ]
    conf_overall_md = dataframe_to_markdown(conf_overall_view, digits=6)
    conf_subject_md = dataframe_to_markdown(conf_subject_view, digits=6)
    controlled_view = pd.DataFrame()
    if not controlled_group_df.empty:
        controlled_cols = [
            c
            for c in [
                "cohort",
                "n_samples",
                "positive_rate",
                "f1_pos",
                "recall_pos",
                "macro_f1",
                "accuracy",
                "delta_f1_pos_vs_all",
                "delta_macro_f1_vs_all",
            ]
            if c in controlled_group_df.columns
        ]
        if controlled_cols:
            controlled_view = controlled_group_df[controlled_cols].copy()
            controlled_view = controlled_view.rename(
                columns={
                    "cohort": "group",
                    "n_samples": "n",
                    "positive_rate": "posR",
                    "f1_pos": "F1+",
                    "recall_pos": "Rec+",
                    "macro_f1": "mF1",
                    "accuracy": "Acc",
                    "delta_f1_pos_vs_all": "dF1+_vs_all",
                    "delta_macro_f1_vs_all": "dMF1_vs_all",
                }
            )
    controlled_md = dataframe_to_markdown(controlled_view, digits=6)
    controlled_note = "Controlled-group table unavailable."
    if not controlled_group_df.empty:
        p_part = controlled_group_df[controlled_group_df["cohort"] == "P"]
        c_part = controlled_group_df[controlled_group_df["cohort"] == "C"]
        if not p_part.empty and not c_part.empty:
            p_f1 = to_float(p_part.iloc[0].get("f1_pos"))
            c_f1 = to_float(c_part.iloc[0].get("f1_pos"))
            p_delta = to_float(p_part.iloc[0].get("delta_f1_pos_vs_all"))
            c_delta = to_float(c_part.iloc[0].get("delta_f1_pos_vs_all"))
            controlled_note = (
                f"Under controlled comparison (same run, same thresholding protocol, only group changes), "
                f"`P` has F1+={format_value(p_f1)} (Δvs all={format_value(p_delta)}) while "
                f"`C` has F1+={format_value(c_f1)} (Δvs all={format_value(c_delta)}). "
                "Model selection should prioritize patient metrics when trade-offs exist."
            )
    activity_view = pd.DataFrame()
    if not activity_df.empty:
        act_cols = [c for c in ["activity", "n_windows", "positive_rate", "f1_pos", "macro_f1", "pr_auc"] if c in activity_df.columns]
        if act_cols:
            activity_view = activity_df[act_cols].copy()
    activity_md = dataframe_to_markdown(activity_view, digits=6, max_rows=20)

    low_activity_text = "No activity-level data available."
    if not activity_view.empty and "f1_pos" in activity_view.columns and "activity" in activity_view.columns:
        low_df = activity_view.sort_values("f1_pos", ascending=True).head(3)
        low_pairs = [f"activity={format_value(r['activity'])}, F1+={format_value(r['f1_pos'])}" for _, r in low_df.iterrows()]
        low_activity_text = "; ".join(low_pairs)

    error_case_lines = [f"- `error_cases/{p}`" for p in error_case_paths[:8]]
    if not error_case_lines:
        error_case_lines = ["- _No error-case plots found for the primary run._"]

    eval_md = f"""
## 7. Evaluation and Error Analysis
- Primary metrics: Macro-F1, F1+, Precision+, Recall+, Balanced Accuracy, PR-AUC, ROC-AUC, chosen for imbalance-sensitive interpretation [4], [5].
- Class-imbalance analysis includes patient-focused metrics, confusion matrices, and fold-level failure count.
- Patient folds with `f1_pos = 0`: **{len(patient_zero_folds)}** ({zero_fold_text}).

### Confusion (Overall)
{conf_overall_md}

### Confusion (By Subject Type)
{conf_subject_md}

### Controlled-Variable Group Analysis (Overall vs C vs P)
Protocol: same primary run, same prediction source, same thresholding protocol; only the grouping variable changes (`all`, `C`, `P`).

{controlled_md}

Interpretation: {controlled_note}

### Activity Breakdown
{activity_md}

Hardest activities (by F1+): {low_activity_text}

### Representative Error Cases
{"\n".join(error_case_lines)}

Figures:
- `figures/confusion_overall.png`
- `figures/confusion_subject_type_C.png`
- `figures/confusion_subject_type_P.png`
- `figures/confusion_fold_*.png` (per-fold set)
"""

    citation_map_md = """
## 8. Method-to-Citation Mapping
- [1] informs the protective-behavior problem framing and multimodal signal assumptions (MoCap + sEMG).
- [2] motivates Transformer-based temporal attention in fusion models.
- [3] motivates TCN-style temporal baselines for sequence comparison.
- [4] motivates PR-AUC usage under class imbalance.
- [5] motivates reporting multiple class-aware metrics rather than relying on a single score.
"""

    reproducibility_md = f"""
## 9. Reproducibility
- Full command list: `reproduce_commands.sh`
- Config snapshots: `configs/`
- Source evidence list: `source_refs.txt`
- Artifact hash manifest: `artifacts_manifest.json`
- Primary run path: `{primary_run}`
- Metrics source path: `{primary_metrics_run}`
"""

    limitations_md = """
## 10. Limitations
- Stage C minimal rescue did not outperform the selected primary run.
- Some historical runs used older evaluator outputs; missing patient-specific files were reconstructed from canonical CSV outputs.
- Threshold optimization and class imbalance handling remain sensitive on specific patient folds with sparse positives.
"""

    bibliography_md = """
## 11. Bibliography
[1] A. Aung et al., "Automated detection of pain-related protective behavior in people with chronic pain," *IEEE Journal of Biomedical and Health Informatics*.

[2] A. Vaswani et al., "Attention Is All You Need," in *NeurIPS*, 2017.

[3] S. Bai, J. Z. Kolter, and V. Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling," 2018.

[4] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, 2015.

[5] D. Chicco and G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation," *BMC Genomics*, 2020.
"""

    stagec_screen_md = "_No data_"
    if not stagec_screen_df.empty:
        stagec_screen_view = stagec_screen_df.copy()
        if "run_name" in stagec_screen_view.columns:
            stagec_screen_view["run_name"] = stagec_screen_view["run_name"].map(short_run_name)
        if "variant" in stagec_screen_view.columns:
            stagec_screen_view["variant"] = stagec_screen_view["variant"].map(short_variant_name)
        screen_cols = [
            c
            for c in ["run_name", "variant", "label_ratio", "overall_macro_f1", "overall_f1_pos", "patient_f1_pos", "patient_recall_pos"]
            if c in stagec_screen_view.columns
        ]
        if screen_cols:
            stagec_screen_md = dataframe_to_markdown(
                stagec_screen_view[screen_cols].rename(
                    columns={
                        "run_name": "model",
                        "variant": "f",
                        "label_ratio": "lr",
                        "overall_macro_f1": "mF1",
                        "overall_f1_pos": "F1+",
                        "patient_f1_pos": "P_F1+",
                        "patient_recall_pos": "P_Rec+",
                    }
                ),
                digits=6,
            )

    stagec_rescue_md = "_No data_"
    if not stagec_rescue_df.empty:
        stagec_rescue_view = stagec_rescue_df.copy()
        if "run_name" in stagec_rescue_view.columns:
            stagec_rescue_view["run_name"] = stagec_rescue_view["run_name"].map(short_run_name)
        rescue_cols = [c for c in ["run_name", "overall_macro_f1", "overall_f1_pos", "patient_f1_pos", "patient_recall_pos"] if c in stagec_rescue_view.columns]
        if rescue_cols:
            stagec_rescue_md = dataframe_to_markdown(
                stagec_rescue_view[rescue_cols].rename(
                    columns={
                        "run_name": "model",
                        "overall_macro_f1": "mF1",
                        "overall_f1_pos": "F1+",
                        "patient_f1_pos": "P_F1+",
                        "patient_recall_pos": "P_Rec+",
                    }
                ),
                digits=6,
            )

    stageab_md = "_No data_"
    if not stageab_df.empty:
        stageab_view = stageab_df.copy()
        if "source" in stageab_view.columns:
            stageab_view["source"] = stageab_view["source"].map(short_source_name)
        if "run_name" in stageab_view.columns:
            stageab_view["run_name"] = stageab_view["run_name"].map(short_run_name)
        if "variant" in stageab_view.columns:
            stageab_view["variant"] = stageab_view["variant"].map(short_variant_name)
        stageab_cols = [c for c in ["source", "run_name", "overall_macro_f1", "overall_f1_pos", "patient_f1_pos", "patient_recall_pos"] if c in stageab_view.columns]
        if stageab_cols:
            stageab_md = dataframe_to_markdown(
                stageab_view[stageab_cols].rename(
                    columns={
                        "source": "src",
                        "run_name": "model",
                        "overall_macro_f1": "mF1",
                        "overall_f1_pos": "F1+",
                        "patient_f1_pos": "P_F1+",
                        "patient_recall_pos": "P_Rec+",
                    }
                ),
                digits=6,
                max_rows=20,
            )

    appendix_stagec_md = f"""
## 12. Appendix: Stage C / Stage A-B Evidence
Stage C is included as appendix evidence and is not used as the headline result.

### Stage C Screen Summary
{stagec_screen_md}

### Stage C Rescue Summary
{stagec_rescue_md}

### Stage A/B Combined Summary
{stageab_md}
"""

    report_text = "\n\n".join(
        [
            objective_md.strip(),
            feature_md.strip(),
            optimization_md.strip(),
            main_md.strip(),
            fusion_md.strip(),
            baseline_md.strip(),
            eval_md.strip(),
            citation_map_md.strip(),
            reproducibility_md.strip(),
            limitations_md.strip(),
            bibliography_md.strip(),
            appendix_stagec_md.strip(),
            "",
        ]
    )
    out_fp.write_text(report_text, encoding="utf-8")


def run_checks(
    output_dir: Path,
    primary_eval: dict[str, Any],
    primary_patient: dict[str, Any],
    patient_zero_folds: list[str],
    expected_feature_set: str,
) -> None:
    required_files = [
        output_dir / "part2_report.md",
        output_dir / "part2_report.pdf",
        output_dir / "artifacts_manifest.json",
        output_dir / "reproduce_commands.sh",
        output_dir / "source_refs.txt",
    ]
    for fp in required_files:
        if not fp.exists() or fp.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty required file: {fp}")

    if len(list((output_dir / "tables").glob("*.csv"))) < 8:
        raise RuntimeError("Expected at least 8 CSV files under tables/")
    if len(list((output_dir / "figures").glob("*.png"))) < 3:
        raise RuntimeError("Expected at least 3 PNG files under figures/")
    controlled_fp = output_dir / "tables" / "controlled_group_comparison.csv"
    if not controlled_fp.exists() or controlled_fp.stat().st_size == 0:
        raise RuntimeError("Missing controlled_group_comparison.csv under tables/")

    source_overall = primary_eval["overall_metrics"]
    built_overall_df = pd.read_csv(output_dir / "tables" / "primary_overall_metrics.csv")
    built_overall = built_overall_df.iloc[0].to_dict()
    for metric in [
        "macro_f1",
        "f1_pos",
        "precision_pos",
        "recall_pos",
        "balanced_accuracy",
        "accuracy",
        "roc_auc",
        "pr_auc",
        "tp",
        "tn",
    ]:
        src = to_float(source_overall.get(metric))
        got = to_float(built_overall.get(metric))
        if src is None or got is None:
            raise RuntimeError(f"Consistency check failed for metric {metric}: missing value")
        if abs(src - got) > 1e-9:
            raise RuntimeError(f"Consistency check failed for {metric}: source={src}, built={got}")

    built_patient_df = pd.read_csv(output_dir / "tables" / "primary_patient_metrics.csv")
    built_patient = built_patient_df.iloc[0].to_dict()
    for metric in ["f1_pos", "recall_pos"]:
        src = to_float(primary_patient.get(metric))
        got = to_float(built_patient.get(metric))
        if src is None or got is None or abs(src - got) > 1e-9:
            raise RuntimeError(f"Patient metric mismatch for {metric}: source={src}, built={got}")

    zero_df = pd.read_csv(output_dir / "tables" / "primary_patient_zero_f1_folds.csv")
    got_count = int((zero_df["is_zero_f1"] == 1).sum())
    if got_count != len(patient_zero_folds):
        raise RuntimeError(
            f"Zero-f1 fold count mismatch: expected={len(patient_zero_folds)}, got={got_count}"
        )

    report_fp = output_dir / "part2_report.md"
    report_text = report_fp.read_text(encoding="utf-8")
    if f"Feature set from primary effective config: `{expected_feature_set}`." not in report_text:
        raise RuntimeError("Report does not match primary effective config feature_set.")
    if "### Activity Breakdown" not in report_text:
        raise RuntimeError("Report is missing activity breakdown section.")
    if "### Controlled-Variable Group Analysis (Overall vs C vs P)" not in report_text:
        raise RuntimeError("Report is missing controlled-variable group analysis section.")
    if "Representative Error Cases" not in report_text:
        raise RuntimeError("Report is missing representative error-case section.")

    bib_match = re.search(r"##\s+\d+\.\s+Bibliography", report_text)
    pre_bib = report_text[: bib_match.start()] if bib_match else report_text
    if "[1]" not in pre_bib:
        raise RuntimeError("Expected in-text citation [1] before bibliography.")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    output_dir = resolve_path(repo_root, args.output_dir)
    primary_run = resolve_path(repo_root, args.primary_run)
    primary_metrics_run = primary_run
    if args.primary_metrics_source.strip().lower() != "auto":
        primary_metrics_run = resolve_path(repo_root, args.primary_metrics_source)
    fusion_runs = [resolve_path(repo_root, p.strip()) for p in args.fusion_runs.split(",") if p.strip()]
    baseline_summary_fp = resolve_path(repo_root, args.baseline_summary)
    distinction_summary_fp = resolve_path(repo_root, args.distinction_summary)
    stagec_screen_fp = resolve_path(repo_root, args.stagec_screen)
    stagec_rescue_fp = resolve_path(repo_root, args.stagec_rescue)
    optimization_summary_fp = resolve_path(repo_root, args.optimization_summary)

    require_dir(primary_run)
    require_dir(primary_metrics_run)
    for run in fusion_runs:
        require_dir(run)
    primary_effective_cfg = read_yaml(primary_run / "effective_config.yaml")
    primary_feature_set = safe_get_str(primary_effective_cfg, ["data", "feature_set"], "raw")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    configs_dir = output_dir / "configs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    primary_eval = read_json(primary_metrics_run / "evaluation_summary.json")
    primary_overall = dict(primary_eval["overall_metrics"])
    primary_patient = pick_patient_metrics(primary_metrics_run, primary_eval)
    bootstrap_ci = dict(primary_eval.get("bootstrap_ci", {}))
    patient_zero_folds = collect_primary_fold_failures(primary_metrics_run)

    pd.DataFrame([primary_overall]).to_csv(tables_dir / "primary_overall_metrics.csv", index=False)
    pd.DataFrame([primary_patient]).to_csv(tables_dir / "primary_patient_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "metric": metric,
                "mean": to_float(ci.get("mean")),
                "ci95_low": to_float(ci.get("ci95_low")),
                "ci95_high": to_float(ci.get("ci95_high")),
            }
            for metric, ci in bootstrap_ci.items()
        ]
    ).to_csv(tables_dir / "primary_bootstrap_ci.csv", index=False)
    pd.DataFrame(
        [
            {"fold_subject": fold_id, "is_zero_f1": 1}
            for fold_id in patient_zero_folds
        ],
        columns=["fold_subject", "is_zero_f1"],
    ).to_csv(tables_dir / "primary_patient_zero_f1_folds.csv", index=False)

    confusion_overall_df, confusion_subject_df, _ = build_confusions(primary_run, tables_dir, figures_dir)
    controlled_group_df = build_controlled_group_table(confusion_overall_df, confusion_subject_df)
    controlled_group_df.to_csv(tables_dir / "controlled_group_comparison.csv", index=False)

    stageb_df = read_optional_csv(baseline_summary_fp, "baseline-summary")
    fusion_names = {run.name for run in fusion_runs}
    if not stageb_df.empty and "run_name" in stageb_df.columns:
        fusion_df = stageb_df[stageb_df["run_name"].isin(fusion_names)].copy()
    else:
        fusion_df = pd.DataFrame()
    if len(fusion_df) < len(fusion_runs):
        fallback_rows = [load_run_metrics(run) for run in fusion_runs if (run / "evaluation_summary.json").exists()]
        fusion_df = pd.DataFrame(fallback_rows)
    if not fusion_df.empty and "overall_macro_f1" in fusion_df.columns:
        fusion_df = fusion_df.sort_values("overall_macro_f1", ascending=False)

    if not stageb_df.empty and "run_name" in stageb_df.columns:
        baseline_df = stageb_df[~stageb_df["run_name"].isin(fusion_names)].copy()
    else:
        baseline_df = pd.DataFrame()
    if not baseline_df.empty and "overall_macro_f1" in baseline_df.columns:
        baseline_df = baseline_df.sort_values("overall_macro_f1", ascending=False)

    stageab_df = read_optional_csv(distinction_summary_fp, "distinction-summary")
    stagec_screen_df = read_optional_csv(stagec_screen_fp, "stagec-screen")
    stagec_rescue_df = read_optional_csv(stagec_rescue_fp, "stagec-rescue")
    optimization_df = read_optional_csv(optimization_summary_fp, "optimization-summary")

    activity_df = read_optional_csv(primary_run / "metrics_by_activity.csv", "primary-activity")
    if activity_df.empty and primary_metrics_run != primary_run:
        activity_df = read_optional_csv(primary_metrics_run / "metrics_by_activity.csv", "metrics-source-activity")
    activity_df.to_csv(tables_dir / "primary_activity_metrics.csv", index=False)

    error_case_paths: list[str] = []
    error_dir = primary_run / "error_cases"
    if error_dir.exists():
        error_case_paths = [p.name for p in sorted(error_dir.glob("*.png"))]
    pd.DataFrame({"error_case_file": error_case_paths}).to_csv(tables_dir / "primary_error_cases.csv", index=False)

    fusion_df = sanitize_dataframe_labels(fusion_df, ["run_name"])
    baseline_df = sanitize_dataframe_labels(baseline_df, ["run_name"])
    stageab_df = sanitize_dataframe_labels(stageab_df, ["run_name", "source"])
    stagec_screen_df = sanitize_dataframe_labels(stagec_screen_df, ["run_name", "variant"])
    stagec_rescue_df = sanitize_dataframe_labels(stagec_rescue_df, ["run_name"])
    optimization_df = sanitize_dataframe_labels(optimization_df, ["run_name", "variant"])

    if "run_name" in fusion_df.columns:
        fusion_df["run_name"] = fusion_df["run_name"].map(short_run_name)
    if "run_name" in baseline_df.columns:
        baseline_df["run_name"] = baseline_df["run_name"].map(short_run_name)
    if "run_name" in stageab_df.columns:
        stageab_df["run_name"] = stageab_df["run_name"].map(short_run_name)
    if "source" in stageab_df.columns:
        stageab_df["source"] = stageab_df["source"].map(short_source_name)
    if "variant" in stageab_df.columns:
        stageab_df["variant"] = stageab_df["variant"].map(short_variant_name)
    if "run_name" in stagec_screen_df.columns:
        stagec_screen_df["run_name"] = stagec_screen_df["run_name"].map(short_run_name)
    if "variant" in stagec_screen_df.columns:
        stagec_screen_df["variant"] = stagec_screen_df["variant"].map(short_variant_name)
    if "run_name" in stagec_rescue_df.columns:
        stagec_rescue_df["run_name"] = stagec_rescue_df["run_name"].map(short_run_name)
    if "run_name" in optimization_df.columns:
        optimization_df["run_name"] = optimization_df["run_name"].map(short_run_name)
    if "variant" in optimization_df.columns:
        optimization_df["variant"] = optimization_df["variant"].map(short_variant_name)

    fusion_df.to_csv(tables_dir / "fusion_comparison.csv", index=False)
    baseline_df.to_csv(tables_dir / "baseline_ablation_comparison.csv", index=False)
    stageab_df.to_csv(tables_dir / "stageAB_summary.csv", index=False)
    stagec_screen_df.to_csv(tables_dir / "stagec_screen_summary.csv", index=False)
    stagec_rescue_df.to_csv(tables_dir / "stagec_rescue_summary.csv", index=False)
    optimization_df.to_csv(tables_dir / "optimization_summary.csv", index=False)

    source_refs: list[str] = [
        f"Primary run: {primary_run} (config, confusion, error-case source)",
        f"Primary metrics source: {primary_metrics_run} (overall metrics + bootstrap CI)",
        "Primary metrics source: fold metrics (patient zero-F1 fold analysis)",
        "Primary run: predictions_all_folds (confusion reconstruction source)",
        "Controlled-group comparison source: overall vs subject_type confusion tables (same run/same threshold protocol)",
        "Fusion comparison source: Stage B summary",
        "Stage A/B combined source summary",
        "Stage C screen summary",
        "Stage C rescue summary",
        "Primary run: activity-level metrics",
    ]
    if not optimization_df.empty:
        source_refs.append("Stage D candidate optimization summary")
    for run in fusion_runs:
        source_refs.append(f"Fusion run ({short_run_name(sanitize_label(run.name))}): evaluation summary")
        if (run / "metrics_patient_only.json").exists():
            source_refs.append(f"Fusion run ({short_run_name(sanitize_label(run.name))}): patient-only metrics")

    primary_effective = primary_run / "effective_config.yaml"
    if primary_effective.exists():
        cfg_text = sanitize_text_blob(primary_effective.read_text(encoding="utf-8"))
        (configs_dir / "effective_config_primary.yaml").write_text(cfg_text, encoding="utf-8")
        source_refs.append("Primary run: effective config snapshot")
    cfg_name_map = {
        "dgx_fusion_early.yaml": "fusion_early.yaml",
        "dgx_fusion_middle.yaml": "fusion_middle.yaml",
        "dgx_fusion_late.yaml": "fusion_late.yaml",
        "dgx_main.yaml": "main.yaml",
    }
    for src_cfg, dst_cfg in cfg_name_map.items():
        cfg_fp = repo_root / "configs" / src_cfg
        if cfg_fp.exists():
            cfg_text = sanitize_text_blob(cfg_fp.read_text(encoding="utf-8"))
            (configs_dir / dst_cfg).write_text(cfg_text, encoding="utf-8")
            source_refs.append(f"Config snapshot: {dst_cfg}")

    report_md_fp = output_dir / "part2_report.md"
    write_report(
        out_fp=report_md_fp,
        primary_run=primary_run,
        primary_metrics_run=primary_metrics_run,
        primary_effective_cfg=primary_effective_cfg,
        primary_overall=primary_overall,
        primary_patient=primary_patient,
        bootstrap_ci=bootstrap_ci,
        patient_zero_folds=patient_zero_folds,
        fusion_df=fusion_df,
        baseline_df=baseline_df,
        stageab_df=stageab_df,
        stagec_screen_df=stagec_screen_df,
        stagec_rescue_df=stagec_rescue_df,
        confusion_overall_df=confusion_overall_df,
        confusion_subject_df=confusion_subject_df,
        controlled_group_df=controlled_group_df,
        activity_df=activity_df,
        optimization_df=optimization_df,
        error_case_paths=error_case_paths,
    )

    pdf_fp = output_dir / "part2_report.pdf"
    pdf_backend = render_pdf(report_md_fp, pdf_fp)

    optimization_summary_arg = optimization_summary_fp if optimization_summary_fp.exists() else None
    write_reproduce_commands(
        output_dir / "reproduce_commands.sh",
        output_dir=output_dir,
        primary_run=primary_run,
        optimization_summary=optimization_summary_arg,
    )
    write_source_refs(output_dir / "source_refs.txt", source_refs)
    build_manifest(output_dir)
    run_checks(
        output_dir,
        primary_eval,
        primary_patient,
        patient_zero_folds,
        expected_feature_set=primary_feature_set,
    )

    print(f"Submission package generated at: {output_dir}")
    print(f"PDF backend: {pdf_backend}")
    print(f"Tables: {len(list(tables_dir.glob('*.csv')))}")
    print(f"Figures: {len(list(figures_dir.glob('*.png')))}")


if __name__ == "__main__":
    main()
