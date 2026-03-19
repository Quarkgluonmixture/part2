#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
PYTHON_BIN="$(resolve_python_bin "$REPO_ROOT")"

run_cfg() {
  local cfg="$1"
  echo "========== STAGE B TRAIN: $cfg =========="
  "$PYTHON_BIN" main.py train --config "$cfg" --fold all
  echo "========== STAGE B EVAL: $cfg =========="
  "$PYTHON_BIN" main.py evaluate --config "$cfg" --checkpoint auto
}

run_cfg "configs/dgx_fusion_early.yaml"
run_cfg "configs/dgx_fusion_middle.yaml"
run_cfg "configs/dgx_fusion_late.yaml"

mk_baseline_cfg() {
  local cfg_path="$1"
  local run_name="$2"
  local variant="$3"
  local stride="$4"

  cat > "$cfg_path" <<YAML
data:
  feature_set: raw

window:
  stride: ${stride}

model:
  variant: ${variant}

train:
  run_name: ${run_name}
  seeds: [42]
  batch_size: 64
  max_epoch: 40
  early_stop: 8
  device: auto
  amp: true
  num_workers: 0
  pin_memory: false

evaluate:
  threshold: 0.5
  use_existing_pred: true
  bootstrap_iters: 500
  top_error_plots: 4
YAML
}

run_baseline() {
  local run_name="$1"
  local variant="$2"
  local stride="$3"
  local cfg
  cfg="$(mktemp /tmp/part2_stageB_XXXX.yaml)"
  mk_baseline_cfg "$cfg" "$run_name" "$variant" "$stride"
  run_cfg "$cfg"
  rm -f "$cfg"
}

run_baseline "stageB_baseline_majority" "majority_baseline" "45"
run_baseline "stageB_baseline_single_branch" "single_branch_tcn" "45"
run_baseline "stageB_ablation_no_emg" "dual_branch_no_emg" "45"
run_baseline "stageB_ablation_no_overlap" "middle_fusion_dual_branch" "180"

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import json
import pandas as pd

candidate_names = [
    'dgx_fusion_early_final',
    'dgx_fusion_middle_final',
    'dgx_fusion_late_final',
    'stageB_baseline_majority',
    'stageB_baseline_single_branch',
    'stageB_ablation_no_emg',
    'stageB_ablation_no_overlap',
]

rows = []
for name in candidate_names:
    run = Path('outputs') / name
    eval_fp = run / 'evaluation_summary.json'
    p_fp = run / 'metrics_patient_only.json'
    if not eval_fp.exists():
        continue
    eval_obj = json.loads(eval_fp.read_text())
    p_obj = json.loads(p_fp.read_text()) if p_fp.exists() else {}
    rows.append(
        {
            'run_name': name,
            'overall_macro_f1': eval_obj['overall_metrics'].get('macro_f1'),
            'overall_f1_pos': eval_obj['overall_metrics'].get('f1_pos'),
            'patient_macro_f1': p_obj.get('macro_f1'),
            'patient_f1_pos': p_obj.get('f1_pos'),
            'patient_recall_pos': p_obj.get('recall_pos'),
        }
    )

if rows:
    df = pd.DataFrame(rows).sort_values('overall_macro_f1', ascending=False)
    out = Path('outputs') / 'stageB_summary.csv'
    df.to_csv(out, index=False)
    print(f'Wrote: {out}')
else:
    print('No Stage B runs found.')
PY

echo "Stage B final experiments completed."
