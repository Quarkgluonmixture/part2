#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <input_dir> <output_csv> [config] [checkpoint]"
  exit 1
fi

INPUT_DIR="$1"
OUTPUT_CSV="$2"
CONFIG="${3:-configs/dgx_main.yaml}"
CHECKPOINT="${4:-outputs/dgx_main_dual_branch}"

python main.py predict \
  --config "$CONFIG" \
  --input_dir "$INPUT_DIR" \
  --output "$OUTPUT_CSV" \
  --checkpoint "$CHECKPOINT"

echo "Prediction saved to: $OUTPUT_CSV"
