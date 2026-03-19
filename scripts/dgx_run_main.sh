#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

CONFIG="${1:-configs/dgx_main.yaml}"
export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
# Empty string works more reliably than unset on this host.
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""

PYTHON_BIN="$(resolve_python_bin "$REPO_ROOT")"
LOG_PATH="${LOG_PATH:-$REPO_ROOT/run_main.log}"

: > "$LOG_PATH"
echo "Logging to: $LOG_PATH"

"$PYTHON_BIN" main.py train --config "$CONFIG" --fold all 2>&1 | tee -a "$LOG_PATH"
"$PYTHON_BIN" main.py evaluate --config "$CONFIG" --checkpoint auto 2>&1 | tee -a "$LOG_PATH"

echo "Main experiment done."
