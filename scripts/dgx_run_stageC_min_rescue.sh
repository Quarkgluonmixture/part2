#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_resolve_python.sh"

export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"
export CUDA_MPS_PIPE_DIRECTORY=""
export CUDA_MPS_LOG_DIRECTORY=""
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTHON_BIN="$(resolve_python_bin "$REPO_ROOT")"

model_yaml_for_variant() {
  local variant="$1"
  if [[ "$variant" == "early" ]]; then
    cat <<'YAML'
  variant: early_fusion_temporal
  fusion_channels: 192
  transformer_layers: 2
  transformer_heads: 6
  dropout: 0.2
YAML
    return 0
  fi

  if [[ "$variant" == "middle" ]]; then
    cat <<'YAML'
  variant: middle_fusion_dual_branch
  mocap_channels: 128
  emg_channels: 32
  transformer_layers: 2
  transformer_heads: 4
  dropout: 0.2
YAML
    return 0
  fi

  echo "Unsupported variant: $variant" >&2
  return 1
}

make_cfg() {
  local cfg_path="$1"
  local variant="$2"
  local label_ratio="$3"
  local run_name="$4"
  local seeds="$5"
  local max_epoch="$6"
  local early_stop="$7"
  local bootstrap_iters="$8"
  local top_error_plots="$9"
  local model_yaml
  model_yaml="$(model_yaml_for_variant "$variant")"

  cat > "$cfg_path" <<YAML
data:
  feature_set: engineered
  emg_rms_window: 9

window:
  size: 180
  stride: 45
  label_ratio: ${label_ratio}

model:
${model_yaml}

train:
  run_name: ${run_name}
  seeds: ${seeds}
  batch_size: 32
  max_epoch: ${max_epoch}
  early_stop: ${early_stop}
  learning_rate: 0.0003
  device: auto
  amp: true
  num_workers: 0
  pin_memory: false
  threshold_tuning:
    enabled: true
    min: 0.1
    max: 0.98
    step: 0.02
  weighted_sampler:
    enabled: true

evaluate:
  threshold: 0.5
  use_existing_pred: true
  bootstrap_iters: ${bootstrap_iters}
  top_error_plots: ${top_error_plots}
YAML
}

run_cfg() {
  local cfg_path="$1"
  local run_name="$2"
  local phase="$3"
  local run_dir="outputs/${run_name}"

  if [[ -f "${run_dir}/evaluation_summary.json" ]]; then
    echo "========== ${phase} SKIP: ${run_name} (already completed) =========="
    return 0
  fi

  echo "========== ${phase} TRAIN: ${run_name} =========="
  "$PYTHON_BIN" main.py train --config "$cfg_path" --fold all
  echo "========== ${phase} EVAL: ${run_name} =========="
  "$PYTHON_BIN" main.py evaluate --config "$cfg_path" --checkpoint auto
}

for variant in early middle; do
  for label_ratio in 0.08 0.10 0.12; do
    ratio_tag="${label_ratio//./}"
    run_name="stageC_screen_${variant}_lr${ratio_tag}"
    cfg_path="$(mktemp /tmp/part2_stageC_screen_XXXX.yaml)"
    make_cfg "$cfg_path" "$variant" "$label_ratio" "$run_name" "[42]" "40" "8" "500" "6"
    run_cfg "$cfg_path" "$run_name" "STAGE C SCREEN"
    rm -f "$cfg_path"
  done
done

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import json
import yaml
import pandas as pd

rows = []
for run in sorted(Path("outputs").glob("stageC_screen_*")):
    eval_fp = run / "evaluation_summary.json"
    patient_fp = run / "metrics_patient_only.json"
    cfg_fp = run / "effective_config.yaml"
    if not (eval_fp.exists() and cfg_fp.exists()):
        continue
    eval_obj = json.loads(eval_fp.read_text())
    patient_obj = json.loads(patient_fp.read_text()) if patient_fp.exists() else {}
    cfg_obj = yaml.safe_load(cfg_fp.read_text())
    rows.append(
        {
            "run_name": run.name,
            "variant": cfg_obj["model"]["variant"],
            "label_ratio": float(cfg_obj["window"]["label_ratio"]),
            "overall_macro_f1": eval_obj["overall_metrics"].get("macro_f1"),
            "overall_f1_pos": eval_obj["overall_metrics"].get("f1_pos"),
            "patient_macro_f1": patient_obj.get("macro_f1"),
            "patient_f1_pos": patient_obj.get("f1_pos"),
            "patient_recall_pos": patient_obj.get("recall_pos"),
        }
    )

if rows:
    df = pd.DataFrame(rows).sort_values(
        ["overall_macro_f1", "patient_f1_pos"],
        ascending=[False, False],
    )
    out = Path("outputs/stageC_screen_summary.csv")
    df.to_csv(out, index=False)
    print(f"Wrote: {out}")
    top = df.iloc[0]
    print(
        "BestScreen "
        f"run_name={top['run_name']} variant={top['variant']} "
        f"label_ratio={float(top['label_ratio']):.2f} "
        f"overall_macro_f1={float(top['overall_macro_f1']):.6f} "
        f"patient_f1_pos={float(top['patient_f1_pos']):.6f}"
    )
else:
    print("No Stage C screen runs found.")
PY

best_info="$("$PYTHON_BIN" - <<'PY'
from pathlib import Path
import pandas as pd

fp = Path("outputs/stageC_screen_summary.csv")
if not fp.exists():
    raise SystemExit(1)

df = pd.read_csv(fp)
if df.empty:
    raise SystemExit(1)

best = df.sort_values(
    ["overall_macro_f1", "patient_f1_pos"],
    ascending=[False, False],
).iloc[0]
variant = str(best["variant"])
if variant == "early_fusion_temporal":
    short = "early"
elif variant == "middle_fusion_dual_branch":
    short = "middle"
else:
    raise SystemExit(f"Unsupported best variant: {variant}")

print(f"{short},{float(best['label_ratio']):.2f}")
PY
)"

best_variant="${best_info%%,*}"
best_label_ratio="${best_info##*,}"
best_ratio_tag="${best_label_ratio//./}"
rescue_run_name="stageC_rescue_${best_variant}_lr${best_ratio_tag}_s43_44"
rescue_cfg="$(mktemp /tmp/part2_stageC_rescue_XXXX.yaml)"
make_cfg "$rescue_cfg" "$best_variant" "$best_label_ratio" "$rescue_run_name" "[43, 44]" "80" "12" "1000" "12"
run_cfg "$rescue_cfg" "$rescue_run_name" "STAGE C RESCUE"
rm -f "$rescue_cfg"

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import json
import pandas as pd

rows = []
for run in sorted(Path("outputs").glob("stageC_rescue_*")):
    eval_fp = run / "evaluation_summary.json"
    patient_fp = run / "metrics_patient_only.json"
    if not eval_fp.exists():
        continue
    eval_obj = json.loads(eval_fp.read_text())
    patient_obj = json.loads(patient_fp.read_text()) if patient_fp.exists() else {}
    rows.append(
        {
            "run_name": run.name,
            "overall_macro_f1": eval_obj["overall_metrics"].get("macro_f1"),
            "overall_f1_pos": eval_obj["overall_metrics"].get("f1_pos"),
            "patient_macro_f1": patient_obj.get("macro_f1"),
            "patient_f1_pos": patient_obj.get("f1_pos"),
            "patient_recall_pos": patient_obj.get("recall_pos"),
        }
    )

if rows:
    df = pd.DataFrame(rows).sort_values("overall_macro_f1", ascending=False)
    out = Path("outputs/stageC_rescue_summary.csv")
    df.to_csv(out, index=False)
    print(f"Wrote: {out}")
else:
    print("No Stage C rescue runs found.")
PY

echo "Stage C minimal rescue completed."
