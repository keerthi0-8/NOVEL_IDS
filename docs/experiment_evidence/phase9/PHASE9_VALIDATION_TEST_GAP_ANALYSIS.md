# NOVEL-IDS ? Validation vs Phase 9 Test Error Gap Analysis

Date: 29 December 2026

## Scope
- Validation figures are from the saved primary validation probabilities and train/validation-only labels. The validation diagnostic explicitly records test_data_used=false.
- Test figures are retrospective Phase 9 independent-test metrics. These test outcomes are already exposed and are not used to select or tune models here.
- Validation-full, validation-FAR and test partitions have different sample compositions. Differences are descriptive generalization indicators, not paired statistical estimates.

## Class-wise comparison ? primary model
| Dataset | Class | Validation full F1 (n) | Validation FAR F1 (n) | Phase 9 test F1 (n) | Test minus val-full (pp) |
|---|---|---:|---:|---:|---:|
| nsl_kdd | Normal | 99.70% (13,446) | 99.47% (5,825) | 82.77% (9,606) | -16.93 |
| nsl_kdd | DoS | 99.95% (9,108) | 99.47% (851) | 85.81% (7,060) | -14.13 |
| nsl_kdd | Probe_Recon | 99.39% (2,309) | 98.54% (785) | 75.60% (2,291) | -23.79 |
| nsl_kdd | NSL_R2L | 89.45% (201) | 75.20% (53) | 34.10% (2,856) | -55.35 |
| nsl_kdd | NSL_U2R | 66.67% (10) | 70.59% (9) | 35.29% (67) | -31.37 |
| unsw_nb15 | Normal | 90.78% (10,871) | 88.22% (3,986) | 83.00% (35,528) | -7.79 |
| unsw_nb15 | DoS | 42.68% (2,357) | 28.07% (516) | 27.58% (2,085) | -15.10 |
| unsw_nb15 | Probe_Recon | 73.36% (1,594) | 66.67% (266) | 71.58% (2,358) | -1.78 |
| unsw_nb15 | UNSW_Exploits | 70.65% (6,503) | 85.22% (3,285) | 74.57% (9,330) | +3.92 |
| unsw_nb15 | UNSW_Fuzzers | 67.01% (3,494) | 71.85% (1,418) | 41.06% (5,801) | -25.95 |
| unsw_nb15 | UNSW_Generic | 98.78% (7,281) | 73.87% (210) | 97.93% (17,149) | -0.84 |
| unsw_nb15 | UNSW_Analysis | 25.78% (361) | 40.40% (123) | 0.00% (552) | -25.78 |
| unsw_nb15 | UNSW_Backdoor | 14.55% (293) | 32.91% (58) | 6.89% (579) | -7.66 |
| unsw_nb15 | UNSW_Shellcode | 52.58% (220) | 43.01% (29) | 35.45% (365) | -17.13 |
| unsw_nb15 | UNSW_Worms | 29.41% (25) | 15.38% (9) | 22.95% (44) | -6.46 |

## Diagnostic interpretation
- **NSL_R2L:** validation-full F1 is high (89.45%; n=201) and validation-FAR F1 is 75.20% (n=53), but Phase 9 test F1 is 34.10% (n=2,856). This is a pronounced distribution/generalization gap, not merely a tiny-support artifact in the test set.
- **UNSW_Analysis:** validation-full F1 is 25.78% (n=361), FAR F1 40.40% (n=123), and test F1 0.00% (n=552). The model has difficulty with this class even before the test split, and test performance is worse.
- **UNSW_Backdoor:** validation-full F1 14.55% (n=293), FAR F1 32.91% (n=58), and test F1 6.89% (n=579). Recall remains extremely low on the test partition.
- **UNSW_DoS:** validation-full F1 42.68% (n=2,357), FAR F1 28.07% (n=516), and test F1 27.58% (n=2,085). This is a persistent classification/overlap problem across partitions.
- **UNSW_Fuzzers:** validation-full F1 67.01% (n=3,494) and FAR F1 71.85% (n=1,418), versus test F1 41.06% (n=5,801). This suggests a meaningful domain or feature-distribution gap.
- **UNSW_Worms:** supports are small (validation n=25, FAR n=9, test n=44); all F1 estimates are noisy. Do not overfit the project to this class without multi-seed validation and source-level audit.
- **UNSW_Generic** is robust in validation and test; it is not the priority for improvement.

## Next work ? training/validation only
1. Inspect source-label composition and counts for R2L, Analysis, Backdoor, DoS and Fuzzers in the existing train/validation label artifacts. Confirm the taxonomy map is consistent and no label alias was silently dropped or merged.
2. Compare train-vs-validation feature distributions and missingness for the affected classes, especially the UNSW 78-slot identity representation and dataset-specific slots.
3. Review the existing validation-only FAR subsets and multi-seed evidence. Prioritize experiments that improve class recall without destroying Normal precision or the strong Generic/Exploits classes.
4. Run class-balanced sampling/loss and hierarchical-family heads only as new validation-controlled experiments. Do not alter Phase 9 checkpoints or calibrate against Phase 9 test outcomes.

## Decision
The next experiment should be a **data/label and feature-distribution audit**, followed by a validation-only imbalance experiment. A blanket architecture rewrite is not justified yet. The test set has been used and must not be described as untouched.
