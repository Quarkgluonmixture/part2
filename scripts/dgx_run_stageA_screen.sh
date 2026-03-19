#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
PYTHON_BIN="$(resolve_python_bin "$REPO_ROOT")"

mk_cfg() {
  local cfg_path="$1"
  local variant="$2"
  local preset="$3"

  local mocap_channels="128"
  local emg_channels="32"
  local fusion_channels="192"
  local heads="4"
  local dropout="0.2"
  local lr="0.0003"

  if [[ "$preset" == "a" ]]; then
    mocap_channels="96"
    emg_channels="24"
    fusion_channels="160"
    heads="4"
    dropout="0.25"
    lr="0.00035"
  else
    mocap_channels="128"
    emg_channels="32"
    fusion_channels="216"
    heads="6"
    dropout="0.20"
    lr="0.00030"
  fi

  # Keep d_model % nhead == 0 for each fusion variant.
  if [[ "$preset" == "b" ]]; then
    if [[ "$variant" == "middle_fusion_dual_branch" ]]; then
      heads="8" # d_model = mocap(128)+emg(32)=160, divisible by 8.
    elif [[ "$variant" == "early_fusion_temporal" ]]; then
      heads="6" # d_model = fusion_channels(216), divisible by 6.
    fi
  fi

  cat > "$cfg_path" <<YAML
data:
  feature_set: engineered
  emg_rms_window: 9

model:
  variant: ${variant}
  mocap_channels: ${mocap_channels}
  emg_channels: ${emg_channels}
  fusion_channels: ${fusion_channels}
  transformer_layers: 2
  transformer_heads: ${heads}
  dropout: ${dropout}

train:
  run_name: stageA_${variant}_${preset}
  seeds: [42]
  batch_size: 64
  max_epoch: 40
  early_stop: 8
  learning_rate: ${lr}
  device: auto
  amp: true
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
  bootstrap_iters: 500
  top_error_plots: 4
YAML
}

run_one() {
  local variant="$1"
  local preset="$2"
  local run_dir="outputs/stageA_${variant}_${preset}"

  if [[ -f "${run_dir}/evaluation_summary.json" ]]; then
    echo "========== STAGE A SKIP: ${variant}/${preset} (already completed) =========="
    return 0
  fi

  local tmp_cfg
  tmp_cfg="$(mktemp /tmp/part2_stageA_XXXX.yaml)"
  mk_cfg "$tmp_cfg" "$variant" "$preset"

  echo "========== STAGE A TRAIN: ${variant}/${preset} =========="
  "$PYTHON_BIN" main.py train --config "$tmp_cfg" --fold all

  echo "========== STAGE A EVAL: ${variant}/${preset} =========="
  "$PYTHON_BIN" main.py evaluate --config "$tmp_cfg" --checkpoint auto

  rm -f "$tmp_cfg"
}

for variant in early_fusion_temporal middle_fusion_dual_branch late_fusion_dual_head; do
  run_one "$variant" "a"
  run_one "$variant" "b"
done

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import json
import pandas as pd

root = Path('outputs')
runs = sorted([p for p in root.glob('stageA_*') if p.is_dir()])
rows = []
for run in runs:
    eval_fp = run / 'evaluation_summary.json'
    p_fp = run / 'metrics_patient_only.json'
    if not eval_fp.exists():
        continue
    eval_obj = json.loads(eval_fp.read_text())
    p_obj = json.loads(p_fp.read_text()) if p_fp.exists() else {}
    name = run.name
    parts = name.split('_')
    variant = '_'.join(parts[1:-1]) if len(parts) > 2 else 'unknown'
    preset = parts[-1] if len(parts) > 1 else 'unknown'
    rows.append(
        {
            'run_name': name,
            'variant': variant,
            'preset': preset,
            'overall_macro_f1': eval_obj['overall_metrics'].get('macro_f1'),
            'overall_f1_pos': eval_obj['overall_metrics'].get('f1_pos'),
            'patient_macro_f1': p_obj.get('macro_f1'),
            'patient_f1_pos': p_obj.get('f1_pos'),
            'patient_recall_pos': p_obj.get('recall_pos'),
        }
    )

if rows:
    df = pd.DataFrame(rows).sort_values(['variant', 'overall_macro_f1', 'patient_f1_pos'], ascending=[True, False, False])
    out = root / 'stageA_summary.csv'
    df.to_csv(out, index=False)
    print(f'Wrote: {out}')
else:
    print('No Stage A runs found.')
PY

echo "Stage A screening completed."
