#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${1:-configs/dgx_main.yaml}"

python main.py train --config "$CONFIG" --fold all
python main.py evaluate --config "$CONFIG" --checkpoint "outputs/dgx_main_dual_branch"

echo "Main experiment done: outputs/dgx_main_dual_branch"
