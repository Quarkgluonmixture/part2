#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

run_one() {
  local cfg="$1"
  local run_dir="$2"

  echo "========== TRAIN: $cfg =========="
  python main.py train --config "$cfg" --fold all

  echo "========== EVALUATE: $run_dir =========="
  python main.py evaluate --config "$cfg" --checkpoint "$run_dir"
}

run_one "configs/dgx_main.yaml" "outputs/dgx_main_dual_branch"
run_one "configs/dgx_baseline_majority.yaml" "outputs/dgx_baseline_majority"
run_one "configs/dgx_baseline_single_branch.yaml" "outputs/dgx_baseline_single_branch_tcn"
run_one "configs/dgx_ablation_no_emg.yaml" "outputs/dgx_ablation_no_emg"
run_one "configs/dgx_ablation_no_overlap.yaml" "outputs/dgx_ablation_no_overlap"

echo "All experiments completed."
