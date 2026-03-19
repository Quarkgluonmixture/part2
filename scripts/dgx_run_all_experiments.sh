#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
PYTHON_BIN="$(resolve_python_bin "$REPO_ROOT")"

run_one() {
  local cfg="$1"

  echo "========== TRAIN: $cfg =========="
  "$PYTHON_BIN" main.py train --config "$cfg" --fold all

  echo "========== EVALUATE: latest run for $cfg =========="
  "$PYTHON_BIN" main.py evaluate --config "$cfg" --checkpoint auto
}

run_one "configs/dgx_main.yaml"
run_one "configs/dgx_baseline_majority.yaml"
run_one "configs/dgx_baseline_single_branch.yaml"
run_one "configs/dgx_ablation_no_emg.yaml"
run_one "configs/dgx_ablation_no_overlap.yaml"

echo "All experiments completed."
