#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

ENV_NAME="${ENV_NAME:-affecting}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
BOOTSTRAP_PYTHON="$(resolve_python_bin "$REPO_ROOT")"
CONDA_BASE=""
if command -v conda >/dev/null 2>&1; then
  if command -v timeout >/dev/null 2>&1; then
    CONDA_BASE="$(timeout 15s conda info --base 2>/dev/null || true)"
  else
    CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  fi
fi

if [[ -n "$CONDA_BASE" ]]; then
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"

  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
  fi
  conda activate "$ENV_NAME"
else
  if [[ ! -d ".venv" ]]; then
    "$BOOTSTRAP_PYTHON" -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

PYTHON_BIN="$(command -v python)"

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -r requirements.txt

# Ensure GPU-enabled PyTorch is installed. requirements.txt may pull CPU-only wheels.
if ! "$PYTHON_BIN" - <<'PY'
import importlib
import sys

try:
    torch = importlib.import_module("torch")
except Exception:
    sys.exit(1)

ok = (torch.version.cuda is not None) and torch.cuda.is_available()
sys.exit(0 if ok else 1)
PY
then
  echo "Installing CUDA-enabled PyTorch from: $TORCH_INDEX_URL"
  "$PYTHON_BIN" -m pip uninstall -y torch torchvision torchaudio || true
  "$PYTHON_BIN" -m pip install --index-url "$TORCH_INDEX_URL" torch torchvision torchaudio
fi

"$PYTHON_BIN" - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda_available:', torch.cuda.is_available())
print('torch_cuda:', torch.version.cuda)
print('gpu_count:', torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f'gpu_{i}:', torch.cuda.get_device_name(i))
PY

echo "DGX environment is ready."
