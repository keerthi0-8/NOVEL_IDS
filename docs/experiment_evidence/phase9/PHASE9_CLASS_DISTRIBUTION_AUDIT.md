# NOVEL-IDS ? Class Distribution Audit

Date: 29 December 2026

## Scope
- Train and validation counts come from the existing stage6_trainval_only label artifacts.
- Test counts come only from row totals in the already-saved Phase 9 confusion-matrix CSVs; no test features or predictions were recomputed.
- This is a descriptive split-distribution audit, not model tuning or test-set selection.

## nsl_kdd
- Rows: train 100,778; validation 25,074; Phase 9 test 21,880.
- Unmapped labels: train 0; validation 0.
| Unified class | Train n (%) | Validation n (%) | Test n (%) |
|---|---:|---:|---:|
| DoS | 36,742 (36.46%) | 9,108 (36.32%) | 7,060 (32.27%) |
| NSL_R2L | 794 (0.79%) | 201 (0.80%) | 2,856 (13.05%) |
| NSL_U2R | 42 (0.04%) | 10 (0.04%) | 67 (0.31%) |
| Normal | 53,875 (53.46%) | 13,446 (53.63%) | 9,606 (43.90%) |
| Probe_Recon | 9,325 (9.25%) | 2,309 (9.21%) | 2,291 (10.47%) |
| UNSW_Analysis | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| UNSW_Backdoor | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| UNSW_Exploits | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| UNSW_Fuzzers | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| UNSW_Generic | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| UNSW_Shellcode | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| UNSW_Worms | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

## unsw_nb15
- Rows: train 140,273; validation 32,999; Phase 9 test 73,791.
- Unmapped labels: train 0; validation 0.
| Unified class | Train n (%) | Validation n (%) | Test n (%) |
|---|---:|---:|---:|
| DoS | 9,811 (6.99%) | 2,357 (7.14%) | 2,085 (2.83%) |
| NSL_R2L | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| NSL_U2R | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Normal | 44,800 (31.94%) | 10,871 (32.94%) | 35,528 (48.15%) |
| Probe_Recon | 8,393 (5.98%) | 1,594 (4.83%) | 2,358 (3.20%) |
| UNSW_Analysis | 1,600 (1.14%) | 361 (1.09%) | 552 (0.75%) |
| UNSW_Backdoor | 1,397 (1.00%) | 293 (0.89%) | 579 (0.78%) |
| UNSW_Exploits | 26,714 (19.04%) | 6,503 (19.71%) | 9,330 (12.64%) |
| UNSW_Fuzzers | 14,548 (10.37%) | 3,494 (10.59%) | 5,801 (7.86%) |
| UNSW_Generic | 32,000 (22.81%) | 7,281 (22.06%) | 17,149 (23.24%) |
| UNSW_Shellcode | 906 (0.65%) | 220 (0.67%) | 365 (0.49%) |
| UNSW_Worms | 104 (0.07%) | 25 (0.08%) | 44 (0.06%) |

## Main observations
- The taxonomy mapping audit produced zero unmapped labels in both training and validation partitions. This rules out a simple missing-map explanation for the low test scores, but does not prove that source labels or features are semantically equivalent across partitions.
- NSL-KDD has a strong label-prior shift: NSL_R2L has 794 training rows and 201 validation rows, versus 2,856 Phase 9 test rows. The classifier therefore faces substantially more R2L examples in the test split than it sees in train/validation. U2R is also extremely scarce in training (42 rows) and validation (10 rows).
- UNSW-NB15 test proportions differ from train/validation for several classes. In particular, Normal is much more prevalent in test, while DoS, Fuzzers and Exploits have lower test proportions than in train/validation. These prior shifts can alter both accuracy and per-class behavior.
- Minority classes remain sparse in training: UNSW_Worms 104 train / 25 validation; UNSW_Shellcode 906 / 220; UNSW_Backdoor 1,397 / 293; UNSW_Analysis 1,600 / 361.

## Recommended next step
Investigate whether these train/test prior shifts are expected consequences of the official source split, and audit per-source-label feature distributions within train/validation only. Any balancing experiment must be fitted using training data and selected using validation data; do not rebalance or tune using Phase 9 test counts or metrics.
