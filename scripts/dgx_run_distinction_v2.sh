#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

PHASE="all"
RUN_MODE="background" # background | foreground
LOG_PATH="${REPO_ROOT}/run_distinction_v2.log"
WORKER="0"

usage() {
  cat <<'EOF'
Usage:
  ./scripts/dgx_run_distinction_v2.sh [--phase <baseline|rerun|select|package|all>] [--run-mode <background|foreground>] [--log <log_path>]

Defaults:
  --phase all
  --run-mode background  (nohup + detached, safe when local machine disconnects)
  --log run_distinction_v2.log
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)
      PHASE="${2:-}"
      shift 2
      ;;
    --run-mode)
      RUN_MODE="${2:-}"
      shift 2
      ;;
    --log)
      LOG_PATH="${2:-}"
      shift 2
      ;;
    --worker)
      WORKER="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

case "$PHASE" in
  baseline|rerun|select|package|all) ;;
  *)
    echo "Invalid --phase: $PHASE" >&2
    exit 1
    ;;
esac

case "$RUN_MODE" in
  background|foreground) ;;
  *)
    echo "Invalid --run-mode: $RUN_MODE" >&2
    exit 1
    ;;
esac

if [[ "$WORKER" != "1" && "$RUN_MODE" == "background" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  touch "$LOG_PATH"
  nohup bash "$0" --worker --phase "$PHASE" --run-mode foreground --log "$LOG_PATH" >/dev/null 2>&1 &
  bg_pid="$!"
  echo "[distinction_v2] launched in background."
  echo "[distinction_v2] pid=${bg_pid}"
  echo "[distinction_v2] log=${LOG_PATH}"
  echo "[distinction_v2] monitor: tail -f ${LOG_PATH}"
  exit 0
fi

if [[ "$WORKER" == "1" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  exec >>"$LOG_PATH" 2>&1
fi

# DGX Spark machine quirks guardrails (required).
export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Keep logs quiet/stable in detached mode.
export TQDM_DISABLE="${TQDM_DISABLE:-1}"

PYTHON_BIN="$(resolve_python_bin "$REPO_ROOT")"

BASELINE_RUN="outputs/dgx_fusion_early_final"
R1_RUN="dgx_fusion_early_ext_s42_46"
R3_RUN="dgx_fusion_middle_ext_s42_46"
SUMMARY_CSV="outputs/stageD_candidate_summary.csv"
SELECTED_TXT="outputs/stageD_selected_primary.txt"
SELECTED_JSON="outputs/stageD_selected_primary.json"
OUT_DIR="reports/final_submission"

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] phase=${PHASE} worker=${WORKER} run_mode=${RUN_MODE}"

wait_for_gpu_idle() {
  local wait_timeout_sec="${GPU_WAIT_TIMEOUT_SEC:-0}"   # 0 = wait forever
  local wait_poll_sec="${GPU_WAIT_POLL_SEC:-20}"
  local waited=0

  while true; do
    local active
    active="$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null || true)"
    if [[ -z "${active//[[:space:]]/}" ]]; then
      return 0
    fi

    echo "[wait_gpu] GPU is busy. active_compute_processes:"
    echo "${active}"
    if [[ "${wait_timeout_sec}" -gt 0 && "${waited}" -ge "${wait_timeout_sec}" ]]; then
      echo "[wait_gpu] timeout reached (${wait_timeout_sec}s), aborting this run to avoid pathological slowdown."
      return 1
    fi
    sleep "${wait_poll_sec}"
    waited=$((waited + wait_poll_sec))
  done
}

mk_cfg() {
  local cfg_path="$1"
  local variant="$2"
  local run_name="$3"
  local seeds="$4"
  local label_ratio="$5"

  local model_yaml=""
  if [[ "$variant" == "early_fusion_temporal" ]]; then
    model_yaml="$(cat <<'YAML'
  variant: early_fusion_temporal
  fusion_channels: 192
  transformer_layers: 2
  transformer_heads: 6
  dropout: 0.2
YAML
)"
  elif [[ "$variant" == "middle_fusion_dual_branch" ]]; then
    model_yaml="$(cat <<'YAML'
  variant: middle_fusion_dual_branch
  mocap_channels: 128
  emg_channels: 32
  transformer_layers: 2
  transformer_heads: 4
  dropout: 0.2
YAML
)"
  else
    echo "Unsupported variant: ${variant}" >&2
    return 1
  fi

  cat > "$cfg_path" <<YAML
data:
  feature_set: engineered
  emg_rms_window: 9

window:
  size: 180
  stride: 45
  label_ratio: ${label_ratio}

model:
${model_yaml}

train:
  run_name: ${run_name}
  seeds: ${seeds}
  device: auto
  amp: true
  batch_size: 64
  max_epoch: 80
  early_stop: 12
  learning_rate: 0.0003
  num_workers: 0
  pin_memory: false
  threshold_tuning:
    enabled: true
    min: 0.1
    max: 0.9
    step: 0.02
  weighted_sampler:
    enabled: true

evaluate:
  threshold: 0.5
  use_existing_pred: true
  bootstrap_iters: 1000
  top_error_plots: 12
YAML
}

train_eval_cfg() {
  local cfg_path="$1"
  local run_name="$2"
  local tag="$3"
  local run_dir="outputs/${run_name}"

  if [[ -f "${run_dir}/evaluation_summary.json" ]]; then
    echo "========== ${tag} SKIP: ${run_name} (already completed) =========="
    return 0
  fi

  wait_for_gpu_idle

  echo "========== ${tag} TRAIN: ${run_name} =========="
  "$PYTHON_BIN" main.py train --config "$cfg_path" --fold all
  echo "========== ${tag} EVAL: ${run_name} =========="
  "$PYTHON_BIN" main.py evaluate --config "$cfg_path" --checkpoint "$run_dir"
}

build_stageD_summary() {
  "$PYTHON_BIN" - <<'PY'
from pathlib import Path
import json
import pandas as pd
import yaml

root = Path("outputs")
candidate_names = [
    "dgx_fusion_early_final",
    "dgx_fusion_early_ext_s42_46",
    "stageD_early_lr008",
    "stageD_early_lr010",
    "stageD_early_lr012",
    "dgx_fusion_middle_ext_s42_46",
]

rows = []
for name in candidate_names:
    run = root / name
    eval_fp = run / "evaluation_summary.json"
    if not eval_fp.exists():
        continue
    eval_obj = json.loads(eval_fp.read_text())
    patient_obj = {}
    patient_fp = run / "metrics_patient_only.json"
    if patient_fp.exists():
        patient_obj = json.loads(patient_fp.read_text())
    cfg_obj = {}
    cfg_fp = run / "effective_config.yaml"
    if cfg_fp.exists():
        cfg_obj = yaml.safe_load(cfg_fp.read_text()) or {}
    fold_zero = 0
    fold_fp = run / "fold_metrics.csv"
    if fold_fp.exists():
        fold_df = pd.read_csv(fold_fp)
        if "fold_subject" in fold_df.columns and "f1_pos" in fold_df.columns:
            p_df = fold_df[fold_df["fold_subject"].astype(str).str.startswith("P", na=False)]
            fold_zero = int((pd.to_numeric(p_df["f1_pos"], errors="coerce").fillna(0.0) <= 1e-12).sum())

    rows.append(
        {
            "run_name": name,
            "run_dir": str(run),
            "variant": str((cfg_obj.get("model") or {}).get("variant", "unknown")),
            "feature_set": str((cfg_obj.get("data") or {}).get("feature_set", "unknown")),
            "overall_macro_f1": eval_obj["overall_metrics"].get("macro_f1"),
            "overall_f1_pos": eval_obj["overall_metrics"].get("f1_pos"),
            "patient_f1_pos": patient_obj.get("f1_pos"),
            "patient_recall_pos": patient_obj.get("recall_pos"),
            "patient_zero_f1_fold_count": fold_zero,
        }
    )

out = root / "stageD_candidate_summary.csv"
if not rows:
    pd.DataFrame(
        columns=[
            "run_name",
            "run_dir",
            "variant",
            "feature_set",
            "overall_macro_f1",
            "overall_f1_pos",
            "patient_f1_pos",
            "patient_recall_pos",
            "patient_zero_f1_fold_count",
        ]
    ).to_csv(out, index=False)
    print(f"Wrote empty summary: {out}")
else:
    df = pd.DataFrame(rows)
    df = df.sort_values(["run_name"], ascending=[True])
    df.to_csv(out, index=False)
    print(f"Wrote: {out} rows={len(df)}")
PY
}

select_primary_from_summary() {
  "$PYTHON_BIN" - <<'PY'
from pathlib import Path
import json
import pandas as pd

summary_fp = Path("outputs/stageD_candidate_summary.csv")
selected_txt = Path("outputs/stageD_selected_primary.txt")
selected_json = Path("outputs/stageD_selected_primary.json")
default_run = "outputs/dgx_fusion_early_final"

if not summary_fp.exists():
    selected_txt.write_text(default_run + "\n", encoding="utf-8")
    selected_json.write_text(json.dumps({"selected_run_dir": default_run, "reason": "summary_missing"}, indent=2), encoding="utf-8")
    print("dgx_fusion_early_final")
    raise SystemExit(0)

df = pd.read_csv(summary_fp)
if df.empty:
    selected_txt.write_text(default_run + "\n", encoding="utf-8")
    selected_json.write_text(json.dumps({"selected_run_dir": default_run, "reason": "summary_empty"}, indent=2), encoding="utf-8")
    print("dgx_fusion_early_final")
    raise SystemExit(0)

for col in ["patient_zero_f1_fold_count", "patient_f1_pos", "overall_macro_f1"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["patient_zero_f1_fold_count"] = df["patient_zero_f1_fold_count"].fillna(10**6).astype(int)
df["patient_f1_pos"] = df["patient_f1_pos"].fillna(-1.0)
df["overall_macro_f1"] = df["overall_macro_f1"].fillna(-1.0)
df["variant_pref"] = (df["variant"].astype(str) != "early_fusion_temporal").astype(int)
df = df.sort_values(
    ["patient_zero_f1_fold_count", "patient_f1_pos", "overall_macro_f1", "variant_pref", "run_name"],
    ascending=[True, False, False, True, True],
).reset_index(drop=True)

best = df.iloc[0].to_dict()
selected_run_dir = f"outputs/{best['run_name']}"
selected_txt.write_text(selected_run_dir + "\n", encoding="utf-8")
selected_json.write_text(
    json.dumps(
        {
            "selection_rule": [
                "min patient_zero_f1_fold_count",
                "max patient_f1_pos",
                "max overall_macro_f1",
                "prefer early_fusion_temporal",
            ],
            "selected_run_dir": selected_run_dir,
            "selected_row": best,
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(str(best["run_name"]))
PY
}

phase_baseline() {
  echo "========== PHASE baseline =========="
  build_stageD_summary
  "$PYTHON_BIN" scripts/build_final_submission.py \
    --output-dir "$OUT_DIR" \
    --primary-run "$BASELINE_RUN" \
    --primary-metrics-source auto \
    --optimization-summary "$SUMMARY_CSV"
}

phase_rerun() {
  echo "========== PHASE rerun =========="

  local cfg

  # R1: extended seeds for early fusion.
  cfg="$(mktemp /tmp/part2_stageD_r1_XXXX.yaml)"
  mk_cfg "$cfg" "early_fusion_temporal" "$R1_RUN" "[42,43,44,45,46]" "0.10"
  train_eval_cfg "$cfg" "$R1_RUN" "R1"
  rm -f "$cfg"

  # R2: early fusion with small label-ratio sweep.
  for lr in 0.08 0.10 0.12; do
    local ratio_tag run_name
    ratio_tag="${lr//./}"
    run_name="stageD_early_lr${ratio_tag}"
    cfg="$(mktemp /tmp/part2_stageD_r2_XXXX.yaml)"
    mk_cfg "$cfg" "early_fusion_temporal" "$run_name" "[42,43,44]" "$lr"
    train_eval_cfg "$cfg" "$run_name" "R2"
    rm -f "$cfg"
  done

  build_stageD_summary
  best_run="$(select_primary_from_summary)"
  echo "Current best after R1/R2: ${best_run}"

  # R3: conditional middle-fusion extended seeds when baseline still wins.
  if [[ "$best_run" == "dgx_fusion_early_final" ]]; then
    echo "R3 condition met (baseline still best). Running middle-fusion extended seeds."
    cfg="$(mktemp /tmp/part2_stageD_r3_XXXX.yaml)"
    mk_cfg "$cfg" "middle_fusion_dual_branch" "$R3_RUN" "[42,43,44,45,46]" "0.10"
    train_eval_cfg "$cfg" "$R3_RUN" "R3"
    rm -f "$cfg"
    build_stageD_summary
    best_run="$(select_primary_from_summary)"
    echo "Best after R3: ${best_run}"
  else
    echo "R3 skipped (R1/R2 already beat baseline selection rule)."
  fi
}

phase_select() {
  echo "========== PHASE select =========="
  build_stageD_summary
  best_run="$(select_primary_from_summary)"
  echo "Selected primary: ${best_run}"
}

phase_package() {
  echo "========== PHASE package =========="
  local selected_run
  if [[ -f "$SELECTED_TXT" ]]; then
    selected_run="$(sed -n '1p' "$SELECTED_TXT" | tr -d '\r\n')"
  else
    selected_run="$BASELINE_RUN"
  fi
  if [[ -z "$selected_run" || ! -d "$selected_run" ]]; then
    echo "Selected primary missing, fallback to baseline: ${BASELINE_RUN}"
    selected_run="$BASELINE_RUN"
  fi
  "$PYTHON_BIN" scripts/build_final_submission.py \
    --output-dir "$OUT_DIR" \
    --primary-run "$selected_run" \
    --primary-metrics-source auto \
    --optimization-summary "$SUMMARY_CSV"
  echo "Packaging complete. selected_run=${selected_run}"
}

case "$PHASE" in
  baseline)
    phase_baseline
    ;;
  rerun)
    phase_rerun
    ;;
  select)
    phase_select
    ;;
  package)
    phase_package
    ;;
  all)
    phase_baseline
    phase_rerun
    phase_select
    phase_package
    ;;
esac

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] done phase=${PHASE}"
