# Distinction-Level Report Template

## 1. Objective and Setup
- Task: Protective behavior binary classification (column 73)
- Input features: Columns 1-70 only
- Windowing: 180 frames, stride 45, label ratio >= 0.1
- CV protocol: strict LOSO by subject (N/D held out together)

## 2. Main Results
- Primary metric: Macro-F1 (window-level)
- Secondary metrics: F1+ / Precision+ / Recall+ / Balanced Accuracy / PR-AUC / ROC-AUC
- Report fold-wise and overall mean +/- std
- Include 95% CI from subject-level bootstrap

## 3. Baselines and Ablations
- Majority baseline
- Single-branch TCN (no EMG)
- Ablation without EMG branch
- Ablation without overlap (stride=180)

## 4. Error Analysis
- By subject type (C vs P)
- By activity type (column 71 mode in each window)
- Typical error case plots (probability curve + raw segment)

## 5. Reproducibility
- Config files used
- Seeds: 42/43/44
- Hardware and software versions
- Commands used to reproduce
