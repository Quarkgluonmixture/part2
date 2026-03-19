# Affecting: Protective Behavior Classification

End-to-end pipeline for protective behavior binary classification using the provided `.mat` files.

## Features
- Strict LOSO by subject (`N` and `D` held out together)
- Input leak guard: model features restricted to columns 1-70
- Window-level training/inference (`window=180`, `stride=45`)
- Main model: dual-branch temporal network (MoCap + sEMG) + Transformer + attention pooling
- Baselines/ablations: majority, single-branch TCN, no-EMG, no-overlap
- Reports: fold metrics, overall metrics, bootstrap CI, group breakdown, error plots

## Project Structure
- `affecting/`: source code
- `configs/`: default + baseline/ablation configs
- `reports/report_template.md`: report scaffold
- `tests/`: unit/integration tests

## Setup
```bash
python -m pip install -r requirements.txt
```

## DGX Quickstart
On DGX, run from repository root:
```bash
./scripts/dgx_setup_env.sh
./scripts/dgx_run_main.sh
```

Run all required experiments (main + baselines + ablations):
```bash
./scripts/dgx_run_all_experiments.sh
```

Distinction sprint workflow (two-stage screening + final pack):
```bash
./scripts/dgx_run_stageA_screen.sh
./scripts/dgx_run_stageB_final.sh
./scripts/dgx_run_distinction_pack.sh
```

Distinction v2 workflow (default: detached/background + silent log, safe if local machine disconnects):
```bash
./scripts/dgx_run_distinction_v2.sh --phase all
tail -f run_distinction_v2.log
```

Notes:
- `dgx_run_distinction_v2.sh` waits for GPU idle before each training run (to avoid pathological slowdown from cross-project contention).
- Optional timeout controls: `GPU_WAIT_TIMEOUT_SEC=<sec>` and `GPU_WAIT_POLL_SEC=<sec>`.

Predict on a folder (same `.mat` format):
```bash
./scripts/dgx_predict.sh <input_dir> <output_csv> [config] [checkpoint]
```

One-command quickstart:
```bash
./scripts/dgx_quickstart.sh
```

Machine-specific troubleshooting notes:
- `DGX_SPARK_MACHINE_QUIRKS.md`

## Train
```bash
python main.py train --config configs/default.yaml --fold all
```

Single subject fold:
```bash
python main.py train --config configs/default.yaml --fold P113
```

## Evaluate
Auto-select latest run:
```bash
python main.py evaluate --config configs/default.yaml --checkpoint auto
```

Evaluate a specific run directory:
```bash
python main.py evaluate --config configs/default.yaml --checkpoint outputs/<run_name>
```

Evaluate a single checkpoint file:
```bash
python main.py evaluate --config configs/default.yaml --checkpoint outputs/<run_name>/fold_P113/seed_42/best.pt
```

## Predict
```bash
python main.py predict \
  --config configs/default.yaml \
  --input_dir validation \
  --output outputs/predictions.csv
```

## Baselines / Ablations
```bash
python main.py train --config configs/baseline_majority.yaml --fold all
python main.py train --config configs/baseline_single_branch.yaml --fold all
python main.py train --config configs/ablation_no_emg.yaml --fold all
python main.py train --config configs/ablation_no_overlap.yaml --fold all
```

Three fusion-level configs:
- `configs/dgx_fusion_early.yaml` (early fusion)
- `configs/dgx_fusion_middle.yaml` (middle fusion / dual branch)
- `configs/dgx_fusion_late.yaml` (late fusion)

## Output Artifacts (per run)
- `effective_config.yaml`
- `fold_*/seed_*/best.pt`
- `fold_*/seed_*/test_predictions.csv`
- `fold_*/ensemble_predictions.csv`
- `fold_*/fold_metrics.json`
- `predictions_all_folds.csv`
- `summary.json`
- `evaluation_summary.json`
- `metrics_by_subject_type.csv`
- `metrics_by_activity.csv`
- `evaluation_report.md`
- `error_cases/*.png`

## Run Tests
```bash
python -m unittest discover -s tests -p 'test_*.py'
```
