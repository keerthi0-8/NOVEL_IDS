# NOVEL-IDS Phase 9 ? Error Analysis

Date: 29 December 2026

## Scope and safeguards
- Read-only analysis of the saved Phase 9 metrics and confusion-matrix CSVs.
- No model inference, retraining, threshold changes, or edits to predictions/checkpoints.
- Independent-test results are already exposed and are used here only for retrospective diagnosis; this report is not a tuning/selection basis.

## Dataset-level performance
| Dataset | Model | Rows | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| nsl_kdd | primary | 21,880 | 78.96% | 62.72% | 76.50% |
| nsl_kdd | G1 | 21,880 | 77.48% | 60.65% | 73.95% |
| unsw_nb15 | primary | 73,791 | 76.20% | 46.10% | 78.69% |
| unsw_nb15 | G1 | 73,791 | 74.02% | 51.21% | 77.41% |

## Lowest-performing classes (primary model)
| Dataset | Class | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| nsl_kdd | NSL_R2L | 2,856 | 97.68% | 20.66% | 34.10% |
| nsl_kdd | NSL_U2R | 67 | 83.33% | 22.39% | 35.29% |
| nsl_kdd | Probe_Recon | 2,291 | 73.31% | 78.04% | 75.60% |
| nsl_kdd | Normal | 9,606 | 72.33% | 96.74% | 82.77% |
| nsl_kdd | DoS | 7,060 | 93.64% | 79.19% | 85.81% |
| unsw_nb15 | UNSW_Analysis | 552 | 0.00% | 0.00% | 0.00% |
| unsw_nb15 | UNSW_Backdoor | 579 | 25.84% | 3.97% | 6.89% |
| unsw_nb15 | UNSW_Worms | 44 | 41.18% | 15.91% | 22.95% |
| unsw_nb15 | DoS | 2,085 | 21.15% | 39.62% | 27.58% |
| unsw_nb15 | UNSW_Shellcode | 365 | 23.78% | 69.59% | 35.45% |
| unsw_nb15 | UNSW_Fuzzers | 5,801 | 32.37% | 56.15% | 41.06% |

## Largest class confusions in primary model
Counts are true-class rows predicted as another class; values are from the saved confusion matrices.

### nsl_kdd
| True class | Predicted as | Rows |
|---|---|---:|
| NSL_R2L | Normal | 2,245 |
| DoS | Normal | 1,084 |
| DoS | Probe_Recon | 385 |
| Probe_Recon | DoS | 317 |
| Normal | Probe_Recon | 246 |
| Probe_Recon | Normal | 186 |
| Normal | DoS | 63 |
| NSL_U2R | Normal | 40 |

### unsw_nb15
| True class | Predicted as | Rows |
|---|---|---:|
| Normal | UNSW_Fuzzers | 6,248 |
| Normal | UNSW_Analysis | 1,311 |
| UNSW_Fuzzers | Normal | 1,170 |
| UNSW_Exploits | DoS | 1,132 |
| DoS | UNSW_Exploits | 944 |
| UNSW_Fuzzers | DoS | 931 |
| Normal | UNSW_Exploits | 661 |
| Normal | Probe_Recon | 636 |

### pooled
| True class | Predicted as | Rows |
|---|---|---:|
| Normal | UNSW_Fuzzers | 6,248 |
| NSL_R2L | Normal | 2,245 |
| Normal | UNSW_Analysis | 1,311 |
| UNSW_Fuzzers | Normal | 1,170 |
| DoS | Normal | 1,159 |
| UNSW_Exploits | DoS | 1,132 |
| DoS | UNSW_Exploits | 944 |
| UNSW_Fuzzers | DoS | 931 |

## What the evidence says
- **UNSW-NB15 is the main pooled macro-F1 bottleneck.** Its primary macro-F1 is 46.10%, compared with 62.72% on NSL-KDD.
- **UNSW_Analysis is a complete primary-model miss** in this test confusion matrix (0/552 correct; F1 0%). UNSW_Backdoor recall is 3.97% (23/579 correct), and UNSW_Worms recall is 15.91% (7/44 correct). The Worms support is very small, so its estimate is unstable.
- **UNSW_DoS has a precision/recall imbalance** (precision 21.15%, recall 39.62%); many non-DoS rows are being assigned DoS. UNSW_Fuzzers precision is also low (32.37%) despite 56.15% recall.
- **Normal traffic is a major confusion source:** the UNSW confusion matrix shows many Normal rows assigned to Fuzzers, Analysis, Exploits, and Shellcode. This contributes to the relatively low Normal recall (74.07%).
- **NSL_R2L is the main NSL-KDD weakness:** primary recall 20.66% (590/2,856 correct), with 2,245 true R2L rows predicted Normal. NSL_U2R recall is 22.39% (15/67), but its support is only 67.
- G1 shifts the trade-off rather than solving it: it improves UNSW Analysis (F1 0.00% to 0.68%), Backdoor (6.89% to 14.60%), Worms (22.95% to 45.57%), DoS (27.58% to 33.46%), and Fuzzers recall; but reduces NSL_R2L F1 (34.10% to 17.65%) and Normal recall. G1 pooled macro-F1 is higher, but accuracy is lower. Its test metrics remain post-selection evidence due to the documented G1 development timing.
- **Calibration/thresholding alone is unlikely to fix the core issue.** The dominant evidence is class-specific confusion and poor separability for several attack classes. Threshold work must be designed and selected on training/validation data only, never optimized on these exposed test outcomes.

## Recommended validation-only investigation order
1. Audit class mapping and label provenance for UNSW_Analysis, UNSW_Backdoor, UNSW_Worms, DoS, and Fuzzers; verify source-label-to-unified-taxonomy mapping and counts on training/validation partitions.
2. Inspect train/validation class counts and feature availability for the weak UNSW classes. Check whether the 78-slot shared/dataset-specific feature representation introduces missingness or domain-specific signals for these labels.
3. Build validation-only per-class confusion and calibration diagnostics, including one-vs-rest PR curves and score distributions, then compare across seeds.
4. Test class-balanced loss/sampling and carefully bounded hierarchical classification (attack-vs-normal, then family, then subtype) on training data, with macro-F1 and per-class recall as primary selection criteria.
5. Evaluate any OOD/abstention changes separately: report coverage-risk curves and class-wise rejection rates; do not treat rejected examples as correct classifications.
6. Freeze the selected candidate and configuration before any future independent evaluation. The Phase 9 test set is now exposed and must not be presented as untouched.

## Overall conclusion
The next improvement cycle should focus first on UNSW minority/overlapping classes and NSL_R2L, not a wholesale architecture rewrite. The evidence does not support claiming that a single threshold adjustment or an arbitrary model-size increase will produce 90% results. Any claimed improvement must be demonstrated on validation data across multiple seeds, then evaluated under a separately governed test protocol.
