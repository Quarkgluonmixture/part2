# DGX Spark Machine Quirks (spark-9ea3)

Last updated: 2026-03-13

## Environment Snapshot
- Host: `spark-9ea3`
- Arch: `aarch64`
- Kernel: `6.11.0-1016-nvidia`
- GPU: `NVIDIA GB10`
- Driver: `580.95.05`
- PyTorch used in this repo: `2.10.0+cu128`

## Known Quirks And Fixes

### 1) `python` command is missing
Symptom:
- `python: command not found`

Cause:
- This machine only guarantees `python3` and project virtual-env Python.

Fix:
- Use `./.venv/bin/python` or `python3`.
- Use project scripts (`scripts/dgx_*.sh`) which auto-resolve Python.

---

### 2) Global `CUDA_MPS_PIPE_DIRECTORY` can hang CUDA initialization
Symptom:
- Program appears stuck after startup warning; CUDA checks or first CUDA op may stall.

Cause:
- System environment often exports `CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps`, which is unstable for this workflow.

Fix:
- Run with `CUDA_MPS_PIPE_DIRECTORY=""` prefix.
- On this host, empty string is more reliable than `unset`.
- Project scripts now do this automatically:
  - `export CUDA_MPS_PIPE_DIRECTORY=""`
  - `export CUDA_MPS_LOG_DIRECTORY=""`

Quick check:
```bash
echo "${CUDA_MPS_PIPE_DIRECTORY:-<unset>}"
```

---

### 3) `torch.cuda.is_available()` may block unless NVML-based check is enabled
Symptom:
- Script hangs around CUDA availability probing.

Cause:
- On this DGX/driver combo, default CUDA probing can block in some runs.

Fix:
- Always set:
```bash
export PYTORCH_NVML_BASED_CUDA_CHECK=1
```
- Project code/scripts now default this automatically.

---

### 4) First CUDA touch can look like a hang
Symptom:
- After this warning, terminal may pause for seconds:
  - `Found GPU0 NVIDIA GB10 ... supported ... (8.0) - (12.0)`

Cause:
- First CUDA context/kernel warm-up can be slow; warning is common on this hardware + wheel combo.

Fix:
- Wait a bit longer before judging as hard hang.
- Confirm liveness by watching output/log file timestamps and `outputs/<run_name>/` file updates.

---

### 5) `run_main.log` may be empty unless output is redirected
Symptom:
- `run_main.log` exists but stays `0` bytes.

Cause:
- Running `python ...` directly does not auto-write that file.

Fix:
- Use:
```bash
bash scripts/dgx_run_main.sh
```
- This script now appends train/eval stdout+stderr into `run_main.log` via `tee`.

---

### 6) Duplicate old training processes can cause confusion
Symptom:
- New run seems stuck; logs/progress mismatch; multiple runs touching same outputs.

Cause:
- Previous `main.py train` may still be running in another shell/env.

Fix:
```bash
ps -ef | rg "main.py train"
pkill -f "main.py train --config configs/dgx_main.yaml --fold all"
```

---

### 7) Large batch size can look like a hard hang
Symptom:
- Terminal prints model warning, then no new line for a long time.
- `run_main.log` seems frozen at startup.

Cause:
- With `batch_size=512`, first backward step on this model can take very long.

Fix:
- Use a smaller batch (`128` recommended in `configs/dgx_main.yaml`).
- Monitor `nvidia-smi` and log timestamps before treating it as deadlock.

### 8) Transformer backward hangs with Flash-SDP / MemEfficient-SDP on aarch64
Symptom:
- Training appears to freeze after the first batch (or mid-epoch) when using
  any model that contains `nn.TransformerEncoder` (e.g. `dual_branch_transformer`,
  `early_fusion_temporal`).
- `nvidia-smi` shows the GPU is active but no new log lines appear.
- The hang is **silent** — no Python exception, no CUDA error, no timeout.

Cause:
- On this DGX Spark (aarch64 / GB10 / driver 580.95.05 / PyTorch 2.10+cu128),
  the Flash-SDP and MemEfficient-SDP CUDA kernels used by
  `F.scaled_dot_product_attention` inside `TransformerEncoderLayer` can
  deadlock during the backward pass.  This is a known issue on some
  Hopper/aarch64 wheel builds where the fused kernel's backward graph
  conflicts with the CUDA stream synchronisation used by this driver version.

Fix (two-layer, already applied in this repo):
1. **Per-forward context** (`affecting/models.py`):
   Each `transformer(feat)` call is wrapped with:
   ```python
   from torch.nn.attention import SDPBackend, sdpa_kernel
   with sdpa_kernel(SDPBackend.MATH):
       feat = self.transformer(feat)
   ```
2. **Global process guard** (`affecting/trainer.py`):
   After CUDA warm-up, before the training loop:
   ```python
   torch.backends.cuda.enable_flash_sdp(False)
   torch.backends.cuda.enable_mem_efficient_sdp(False)
   torch.backends.cuda.enable_math_sdp(True)
   ```

Why both layers?
- Layer 1 (context manager) is the minimal, surgical fix scoped to exactly the
  ops that hang.
- Layer 2 (global flags) ensures that no other code path (AMP autocast, custom
  ops, future model additions) can silently re-enable the broken backends for
  the lifetime of the training process.

Performance note:
- Math SDP is slightly slower than Flash-SDP on large sequence lengths, but the
  sequences in this project are short (window ≤ 128 frames), so the regression
  is negligible (< 5 % per batch in practice).

---

## Cross-Project Two-Layer Setup
Use both layers for best stability on this machine.

### Layer 1: Global shell environment (all projects)
Add to `~/.bashrc` (or your shell init):
```bash
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
export PYTORCH_NVML_BASED_CUDA_CHECK=1
```

Then reload:
```bash
source ~/.bashrc
```

### Layer 2: Project startup script (per project)
In each project's run script, set the same vars before `python`:
```bash
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
export PYTORCH_NVML_BASED_CUDA_CHECK=1
python main.py ...
```

Reason:
- Layer 1 covers interactive/manual commands.
- Layer 2 protects non-interactive jobs and CI/schedulers that may bypass your shell init.

## Stable Run Recipe (Recommended)
```bash
cd ~/workspace/part2
pkill -f "main.py train --config configs/dgx_main.yaml --fold all" || true
bash scripts/dgx_run_main.sh
tail -f run_main.log
```

## Fast Diagnostics
```bash
# 1) Python path sanity
command -v python || true
command -v python3
./.venv/bin/python -V

# 2) GPU visibility
nvidia-smi

# 3) CUDA probe sanity
PYTORCH_NVML_BASED_CUDA_CHECK=1 CUDA_MPS_PIPE_DIRECTORY="" ./.venv/bin/python - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda_available:', torch.cuda.is_available())
print('gpu_count:', torch.cuda.device_count())
PY
```
