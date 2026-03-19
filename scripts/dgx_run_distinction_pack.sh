#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
PYTHON_BIN="$(resolve_python_bin "$REPO_ROOT")"

echo "========== DISTINCTION PACK: STAGE A =========="
bash scripts/dgx_run_stageA_screen.sh

echo "========== DISTINCTION PACK: STAGE B =========="
bash scripts/dgx_run_stageB_final.sh

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import pandas as pd

rows = []
for fp in [Path('outputs/stageA_summary.csv'), Path('outputs/stageB_summary.csv')]:
    if fp.exists():
        df = pd.read_csv(fp)
        df.insert(0, 'source', fp.name)
        rows.append(df)

if rows:
    out_df = pd.concat(rows, ignore_index=True)
    out_path = Path('outputs/distinction_pack_summary.csv')
    out_df.to_csv(out_path, index=False)
    print(f'Wrote: {out_path}')
else:
    print('No stage summary files found.')
PY

echo "Distinction pack completed."
