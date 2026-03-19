#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <input_dir> <output_csv> [config] [checkpoint]"
  exit 1
fi

INPUT_DIR="$1"
OUTPUT_CSV="$2"
CONFIG="${3:-configs/dgx_main.yaml}"
CHECKPOINT="${4:-auto}"
export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
PYTHON_BIN="$(resolve_python_bin "$REPO_ROOT")"

"$PYTHON_BIN" main.py predict \
  --config "$CONFIG" \
  --input_dir "$INPUT_DIR" \
  --output "$OUTPUT_CSV" \
  --checkpoint "$CHECKPOINT"

echo "Prediction saved to: $OUTPUT_CSV"
