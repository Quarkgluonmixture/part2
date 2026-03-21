# Affecting: Protective Behavior Classification

A clean, end-to-end pipeline for binary protective behavior classification from multimodal motion and EMG signals.

## What This Project Does
- Loads `.mat` sequence data and builds window-level training samples
- Trains subject-independent models with strict leave-one-subject-out validation
- Supports multimodal fusion variants (early, middle, late)
- Reports class-aware metrics, confusion matrices, and fold-level/generalization summaries

## Core Design
- Inputs are restricted to feature columns `1-70` to avoid leakage
- Windowing defaults: `size=180`, `stride=45`, `label_ratio=0.10`
- Target task: binary protective vs non-protective classification
- Evaluation focuses on imbalanced-class robustness (`Macro-F1`, positive-class `F1`, per-class metrics)

## Repository Layout
- `affecting/`: source package (data, models, engine, trainer, evaluator)
- `configs/`: configuration files for default model, fusion variants, and baselines
- `main.py`: CLI entrypoint
- `requirements.txt`: Python dependencies
- `outputs/`: experiment artifacts (ignored by git)

## Installation
```bash
python3 -m pip install -r requirements.txt
```

## Quick Start
Train with default configuration:
```bash
python3 main.py train --config configs/default.yaml --fold all
```

Evaluate latest run:
```bash
python3 main.py evaluate --config configs/default.yaml --checkpoint auto
```

Run prediction on a folder of `.mat` files:
```bash
python3 main.py predict \
  --config configs/default.yaml \
  --input_dir validation \
  --output outputs/predictions.csv
```

## Common Training Variants
Run baseline/ablation experiments:
```bash
python3 main.py train --config configs/baseline_majority.yaml --fold all
python3 main.py train --config configs/baseline_single_branch.yaml --fold all
python3 main.py train --config configs/ablation_no_emg.yaml --fold all
python3 main.py train --config configs/ablation_no_overlap.yaml --fold all
```

Run fusion-level configurations:
```bash
python3 main.py train --config configs/<fusion_early_config>.yaml --fold all
python3 main.py train --config configs/<fusion_middle_config>.yaml --fold all
python3 main.py train --config configs/<fusion_late_config>.yaml --fold all
```

## Typical Output Artifacts
Each run directory under `outputs/<run_name>/` includes artifacts such as:
- `effective_config.yaml`
- `fold_*/seed_*/best.pt`
- `fold_*/ensemble_predictions.csv`
- `predictions_all_folds.csv`
- `evaluation_summary.json`
- `metrics_by_subject_type.csv`
- `metrics_by_activity.csv`
- `evaluation_report.md`
- `confusion_matrices/*.csv` and `confusion_matrices/*.png`

## Notes
- Dataset files are not included in this repository.
- Keep file naming consistent with the expected parser format (e.g., subject-condition `.mat` naming).
