# Part 2 Final Submission Report

## 1. Objective and Setup
This project targets binary protective-behavior recognition on EmoPain using strict LOSO evaluation.

- Task: classify protective (`1`) vs non-protective (`0`) windows (label from column 73).
- Inputs: columns 1-70 only (MoCap + sEMG), with leakage guard excluding label columns.
- Windowing: size = 180, stride = 45, label ratio = 0.10.
- Validation protocol: strict LOSO by subject, with `N/D` files held out together.
- Primary model variant from effective config: `early_fusion_temporal`.
- Primary run used for headline package: `/home/jiaming/workspace/part2/outputs/dgx_fusion_early_final`.
- Primary metrics source: same as primary run.

## 2. Feature Engineering and Rationale
Feature set from primary effective config: `engineered`.

The primary run uses engineered features built from columns 1-70 only (leakage-safe).

- Raw channels: original MoCap (66) + sEMG (4).
- Velocity (MoCap): `v_t = x_t - x_{t-1}`.
- Acceleration (MoCap): `a_t = v_t - v_{t-1}`.
- EMG RMS envelope (window `w=9`): `r_t = sqrt((1/w) * sum_(i=0)^(w-1) e_(t-i)^2)`.

Design rationale with citations:
- Multimodal protective-behavior cues follow the EmoPain evidence in [1].
- Transformer temporal attention supports long-range dependencies in sequence windows [2].
- PR-centric and class-aware reporting is emphasized for imbalance [4], with complementary caution around single-metric interpretation [5].

## 3. Optimization Protocol and Candidate Selection
Selection priority (lexicographic):
1) minimize `patient_zero_f1_fold_count`,
2) maximize `patient_f1_pos`,
3) maximize `overall_macro_f1`,
4) break ties by preferring early fusion.

| model | f | feature_set | mF1 | F1+ | P_F1+ | P_Rec+ | P_zero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F_E | E | engineered | 0.586548 | 0.378031 | 0.465218 | 0.447257 | 0 |

## 4. Main Results (Primary Run)

### Overall Metrics
| metric | value |
| --- | --- |
| n | 11314.000000 |
| posR | 0.209475 |
| mF1 | 0.586548 |
| F1+ | 0.378031 |
| Prec+ | 0.327363 |
| Rec+ | 0.447257 |
| BAcc | 0.601871 |
| PRAUC | 0.351863 |
| ROCAUC | 0.632778 |

### Patient-Only Metrics
| metric | value |
| --- | --- |
| n | 8175.000000 |
| posR | 0.289908 |
| mF1 | 0.629285 |
| F1+ | 0.465218 |
| Prec+ | 0.484682 |
| Rec+ | 0.447257 |
| BAcc | 0.626557 |
| PRAUC | 0.473287 |
| ROCAUC | 0.660998 |

### Subject Bootstrap 95% CI
| metric | mean | ci95_low | ci95_high |
| --- | --- | --- | --- |
| mF1 | 0.585981 | 0.500776 | 0.660175 |
| F1+ | 0.378066 | 0.229686 | 0.505020 |
| Prec+ | 0.329919 | 0.184779 | 0.460091 |
| Rec+ | 0.462501 | 0.246018 | 0.663564 |
| BAcc | 0.608351 | 0.509732 | 0.694357 |
| ROCAUC | 0.649206 | 0.492023 | 0.776409 |
| PRAUC | 0.361032 | 0.214612 | 0.495499 |

## 5. Fusion Comparison (Early/Middle/Late)
| model | mF1 | F1+ | P_F1+ | P_Rec+ |
| --- | --- | --- | --- | --- |
| F_E | 0.586548 | 0.378031 | 0.465218 | 0.447257 |
| F_M | 0.568348 | 0.351835 | 0.440791 | 0.418565 |
| F_L | 0.529551 | 0.308921 | 0.414934 | 0.391561 |

Interpretation:

- Three fusion levels were implemented and evaluated as required by the rubric.
- Architecture rationale ties to multimodal pain-protective modeling [1], Transformer sequence modeling [2], and temporal convolutional baseline evidence [3].

## 6. Baselines and Ablations
| model | mF1 | F1+ | P_F1+ | P_Rec+ |
| --- | --- | --- | --- | --- |
| AB_noEMG | 0.573966 | 0.350669 | 0.408128 | 0.398312 |
| AB_noOV | 0.573788 | 0.363004 | 0.424045 | 0.437186 |
| B_TCN | 0.552715 | 0.340182 | 0.408907 | 0.426160 |
| B_MAJ | 0.441505 | 0.000000 | 0.000000 | 0.000000 |

## 7. Evaluation and Error Analysis
- Primary metrics: Macro-F1, F1+, Precision+, Recall+, Balanced Accuracy, PR-AUC, ROC-AUC, chosen for imbalance-sensitive interpretation [4], [5].
- Class-imbalance analysis includes patient-focused metrics, confusion matrices, and fold-level failure count.
- Patient folds with `f1_pos = 0`: **0** (None).

### Confusion (Overall)
| group | tp | tn | fp | fn | f1_pos | macro_f1 | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 1060.000000 | 6766.000000 | 2178.000000 | 1310.000000 | 0.378031 | 0.586548 | 0.691709 |

### Confusion (By Subject Type)
| group | tp | tn | fp | fn | f1_pos | macro_f1 | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C | 0.000000 | 2088.000000 | 1051.000000 | 0.000000 | 0.000000 | 0.399464 | 0.665180 |
| P | 1060.000000 | 4678.000000 | 1127.000000 | 1310.000000 | 0.465218 | 0.629285 | 0.701896 |

### Controlled-Variable Group Analysis (Overall vs C vs P)
Protocol: same primary run, same prediction source, same thresholding protocol; only the grouping variable changes (`all`, `C`, `P`).

| group | n | posR | F1+ | Rec+ | mF1 | Acc | dF1+_vs_all | dMF1_vs_all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 11314.000000 | 0.209475 | 0.378031 | 0.447257 | 0.586548 | 0.691709 | 0.000000 | 0.000000 |
| C | 3139.000000 | 0.000000 | 0.000000 | 0.000000 | 0.399464 | 0.665180 | -0.378031 | -0.187084 |
| P | 8175.000000 | 0.289908 | 0.465218 | 0.447257 | 0.629285 | 0.701896 | 0.087187 | 0.042737 |

Interpretation: Under controlled comparison (same run, same thresholding protocol, only group changes), `P` has F1+=0.465218 (Δvs all=0.087187) while `C` has F1+=0.000000 (Δvs all=-0.378031). Model selection should prioritize patient metrics when trade-offs exist.

### Activity Breakdown
| activity | n_windows | positive_rate | f1_pos | macro_f1 | pr_auc |
| --- | --- | --- | --- | --- | --- |
| 0.000000 | 3753.000000 | 0.155875 | 0.285135 | 0.554781 | 0.225515 |
| 1.000000 | 1392.000000 | 0.293103 | 0.344041 | 0.498024 | 0.339268 |
| 2.000000 | 500.000000 | 0.464000 | 0.417495 | 0.413979 | 0.402861 |
| 3.000000 | 309.000000 | 0.550162 | 0.458599 | 0.449694 | 0.525440 |
| 4.000000 | 469.000000 | 0.556503 | 0.592593 | 0.484976 | 0.624969 |
| 5.000000 | 509.000000 | 0.648330 | 0.595813 | 0.481786 | 0.702588 |
| 6.000000 | 1694.000000 | 0.069067 | 0.232955 | 0.572011 | 0.171294 |
| 7.000000 | 2009.000000 | 0.036834 | 0.121212 | 0.521289 | 0.093865 |
| 8.000000 | 679.000000 | 0.284242 | 0.386555 | 0.527744 | 0.360847 |

Hardest activities (by F1+): activity=7.000000, F1+=0.121212; activity=6.000000, F1+=0.232955; activity=0.000000, F1+=0.285135

### Representative Error Cases
- `error_cases/error_000_P921N_16830_17010.png`
- `error_cases/error_001_P300D_17280_17460.png`
- `error_cases/error_002_P492D_3465_3645.png`
- `error_cases/error_003_P54N_3150_3330.png`
- `error_cases/error_004_P921N_16785_16965.png`
- `error_cases/error_005_P300D_17325_17505.png`
- `error_cases/error_006_P699D_9180_9360.png`
- `error_cases/error_007_P699D_22905_23085.png`

Figures:
- `figures/confusion_overall.png`
- `figures/confusion_subject_type_C.png`
- `figures/confusion_subject_type_P.png`
- `figures/confusion_fold_*.png` (per-fold set)

## 8. Method-to-Citation Mapping
- [1] informs the protective-behavior problem framing and multimodal signal assumptions (MoCap + sEMG).
- [2] motivates Transformer-based temporal attention in fusion models.
- [3] motivates TCN-style temporal baselines for sequence comparison.
- [4] motivates PR-AUC usage under class imbalance.
- [5] motivates reporting multiple class-aware metrics rather than relying on a single score.

## 9. Reproducibility
- Full command list: `reproduce_commands.sh`
- Config snapshots: `configs/`
- Source evidence list: `source_refs.txt`
- Artifact hash manifest: `artifacts_manifest.json`
- Primary run path: `/home/jiaming/workspace/part2/outputs/dgx_fusion_early_final`
- Metrics source path: `/home/jiaming/workspace/part2/outputs/dgx_fusion_early_final`

## 10. Limitations
- Stage C minimal rescue did not outperform the selected primary run.
- Some historical runs used older evaluator outputs; missing patient-specific files were reconstructed from canonical CSV outputs.
- Threshold optimization and class imbalance handling remain sensitive on specific patient folds with sparse positives.

## 11. Bibliography
[1] A. Aung et al., "Automated detection of pain-related protective behavior in people with chronic pain," *IEEE Journal of Biomedical and Health Informatics*.

[2] A. Vaswani et al., "Attention Is All You Need," in *NeurIPS*, 2017.

[3] S. Bai, J. Z. Kolter, and V. Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling," 2018.

[4] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, 2015.

[5] D. Chicco and G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation," *BMC Genomics*, 2020.

## 12. Appendix: Stage C / Stage A-B Evidence
Stage C is included as appendix evidence and is not used as the headline result.

### Stage C Screen Summary
| model | f | lr | mF1 | F1+ | P_F1+ | P_Rec+ |
| --- | --- | --- | --- | --- | --- | --- |
| CSE012 | E | 0.120000 | 0.599022 | 0.397080 | 0.454360 | 0.479983 |
| CSE010 | E | 0.100000 | 0.594434 | 0.393120 | 0.477205 | 0.472574 |
| CSM010 | M | 0.100000 | 0.583553 | 0.367968 | 0.457091 | 0.423629 |
| CSM008 | M | 0.080000 | 0.582543 | 0.349720 | 0.414397 | 0.364583 |
| CSM012 | M | 0.120000 | 0.580465 | 0.359425 | 0.452174 | 0.414120 |
| CSE008 | E | 0.080000 | 0.565550 | 0.357119 | 0.436825 | 0.437917 |

### Stage C Rescue Summary
| model | mF1 | F1+ | P_F1+ | P_Rec+ |
| --- | --- | --- | --- | --- |
| CRE012 | 0.602391 | 0.341313 | 0.391381 | 0.285407 |

### Stage A/B Combined Summary
| src | model | mF1 | F1+ | P_F1+ | P_Rec+ |
| --- | --- | --- | --- | --- | --- |
| A | A_E_A | 0.582281 | 0.371612 | 0.450595 | 0.439662 |
| A | A_E_B | 0.578693 | 0.373774 | 0.448297 | 0.458228 |
| A | A_L_A | 0.579787 | 0.378186 | 0.476150 | 0.469620 |
| A | A_L_B | 0.560013 | 0.351220 | 0.463897 | 0.440506 |
| A | A_M_A | 0.591980 | 0.384615 | 0.463605 | 0.451477 |
| A | A_M_B | 0.580138 | 0.368908 | 0.444683 | 0.437553 |
| B | F_E | 0.586548 | 0.378031 | 0.465218 | 0.447257 |
| B | AB_noEMG | 0.573966 | 0.350669 | 0.408128 | 0.398312 |
| B | AB_noOV | 0.573788 | 0.363004 | 0.424045 | 0.437186 |
| B | F_M | 0.568348 | 0.351835 | 0.440791 | 0.418565 |
| B | B_TCN | 0.552715 | 0.340182 | 0.408907 | 0.426160 |
| B | F_L | 0.529551 | 0.308921 | 0.414934 | 0.391561 |
| B | B_MAJ | 0.441505 | 0.000000 | 0.000000 | 0.000000 |

