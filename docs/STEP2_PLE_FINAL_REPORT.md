# NOVEL-IDS — Stage 10 PLE C final evaluation

Date: 2026-12-13

## Executive result

The three-seed validation acceptance gate passed. The selected validation checkpoint is Stage 10 PLE additive variant C, seed 43, best step 5,000, validation mean macro-F1 76.0269%.

The one-shot independent-test evaluation did **not** improve on the original pre-registered primary test result. On the pooled independent test set, PLE C achieved 76.65% accuracy, 45.08% macro-F1 and 77.19% weighted-F1, compared with the original primary result of 76.81%, 47.67% and 77.68%. Differences: -0.16, -2.59 and -0.49 percentage points respectively.

Therefore, do not promote PLE C over the original primary model on the strength of this experiment. Keep the original primary as the default; retain PLE C as a research candidate. The validation gain did not translate into a test gain.

> This model was developed after the primary model's test results were seen; its test numbers are not an unbiased estimate and are shown beside the original, pre-registered result.

## Three-seed validation gate

| Metric | Original A mean | PLE C mean | Change |
|---|---:|---:|---:|
| Mean of dataset macro-F1 | 73.36% | 75.03% | +1.66 pp |
| NSL-KDD macro-F1 | 92.04% | 92.79% | +0.75 pp |
| UNSW-NB15 macro-F1 | 54.69% | 57.27% | +2.58 pp |
| NSL-KDD accuracy | 99.67% | 99.73% | +0.06 pp |
| UNSW-NB15 accuracy | 79.87% | 80.59% | +0.73 pp |

All three matching seeds improved validation accuracy on both datasets. The pre-registered validation gate passed.

Selected checkpoint: C seed43, step 5,000, validation mean macro-F1 76.0269%.

## Independent test scope

Only the independent test partitions were evaluated:

- NSL-KDD: 21,880 rows.
- UNSW-NB15: 73,791 rows.
- Pooled: 95,671 rows.

The overlapping/full test partitions were not evaluated. No test tuning or rerun occurred. The model was calibrated on source training and validation data only.

## Multiclass results

Per-dataset macro-F1 is averaged over classes with nonzero true support. The full 12-class per-class table and confusion matrices remain in results.json.

| Dataset | Rows | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| NSL-KDD (5 supported unified classes) | 21,880 | 77.30% | 57.58% | 73.01% |
| UNSW-NB15 (10 supported unified classes) | 73,791 | 76.46% | 46.39% | 79.22% |
| Pooled unified 12-class | 95,671 | 76.65% | 45.08% | 77.19% |

### Pooled unified 12-class per-class F1

| Class | Support | F1 |
|---|---:|---:|
| Normal | 45,134 | 83.27% |
| DoS | 9,145 | 67.76% |
| Probe_Recon | 4,649 | 82.59% |
| UNSW_Exploits | 9,330 | 72.96% |
| UNSW_Fuzzers | 5,801 | 37.41% |
| UNSW_Generic | 17,149 | 97.93% |
| UNSW_Analysis | 552 | 0.00% |
| UNSW_Backdoor | 579 | 6.76% |
| UNSW_Shellcode | 365 | 30.12% |
| UNSW_Worms | 44 | 21.62% |
| NSL_R2L | 2,856 | 9.62% |
| NSL_U2R | 67 | 30.95% |

The zero and low F1 values are retained; no categories were removed to make the aggregate look better.

## Native source-class results

| Dataset | Native task | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|
| NSL-KDD | 5 families | 77.30% | 57.58% | 73.01% |
| UNSW-NB15 | 10 native classes | 76.46% | 46.39% | 79.22% |

The native confusion matrices are included in results.json.

## Binary attack-vs-normal results

| Dataset | Accuracy | Precision | Recall | F1 | Specificity | FAR |
|---|---:|---:|---:|---:|---:|---:|
| NSL-KDD | 79.34% | 96.70% | 65.41% | 78.03% | 97.15% | 2.85% |
| UNSW-NB15 | 86.54% | 80.70% | 97.33% | 88.24% | 74.93% | 25.07% |
| Pooled | 84.90% | 83.14% | 89.58% | 86.24% | 79.66% | 20.34% |

## Calibration and selective prediction

All calibration values were fitted from source training and validation only:

- Temperature: 0.9298149.
- OOD threshold: 1.4204538 (95th percentile of pooled validation combined OOD score).
- Confidence threshold: 0.4410402 (10th percentile of pooled validation calibrated maximum probability).
- Validation-selected 90%-accuracy confidence threshold: 0.3499458.

| Operating point | Validation coverage | Validation selective accuracy | Test coverage | Test selective accuracy |
|---|---:|---:|---:|---:|
| Frozen p10 confidence threshold | 85.45% | 94.72% | 84.40% | 83.04% |
| Largest validation coverage at >=90% accuracy | 93.08% | 90.01% | 90.01% | 79.29% |

The validation-selected 90%-accuracy operating point did not retain 90% selective accuracy on the independent test set.

### Pooled test risk-coverage table

OOD threshold is fixed at the validation p95. Confidence thresholds are the validation quantiles; these are reported as a diagnostic curve and were not retuned on test.

| Validation confidence quantile | Confidence threshold | Test coverage | Test selective accuracy |
|---:|---:|---:|---:|
| 0% | 0.221713 | 90.60% | 78.95% |
| 10% | 0.441040 | 84.40% | 83.04% |
| 20% | 0.757424 | 66.71% | 91.86% |
| 30% | 0.993479 | 56.55% | 96.21% |
| 40% | 0.999943 | 47.74% | 99.41% |
| 50% | 0.999996 | 37.93% | 99.58% |
| 60% | 0.999998 | 29.35% | 99.71% |
| 70% | 0.999999 | 18.49% | 99.80% |
| 80% | 1.000000 | 8.26% | 99.95% |
| 90% | 1.000000 | 4.73% | 99.98% |
| 100% | 1.000000 | 0.70% | 100.00% |

Test ECE: NSL-KDD 20.53%; UNSW-NB15 6.59%.

## OOD evaluation

The test-only OOD proxy marks NSL-KDD attack names absent from source training as positives. This is a post-hoc proxy, not a strict leave-one-attack-family-out benchmark.

| Scope | Positive rows | Negative rows | AUROC | Average precision | FPR at 95% TPR |
|---|---:|---:|---:|---:|---:|
| NSL-KDD test-only attacks | 3,715 | 18,165 | 87.68% | 57.73% | 36.50% |
| Pooled proxy | 3,715 | 91,956 | 80.52% | 28.95% | 60.16% |
| UNSW-NB15 | 0 | 73,791 | Undefined | Undefined | Undefined |

UNSW has no positive examples under this test-only proxy, so its OOD ranking metrics are undefined, not zero.

## Provenance and outputs

Selected checkpoint:
- C seed43 best checkpoint SHA256: 65d86592ccdc7967bf71dad62b5f5f25834b40e12fdc601a6ab9a4b9cf090991
- Run config SHA256: ad67cc5fea44f59f07dbba9e1597fb4bac1db44a99eb4929f66f8defb0cb39f2
- PLE metadata SHA256: 872bd2ea9bc05b2a136fa13be3711561cceb0f3e9e3653953038947b14c784b3
- PLE edge SHA256: 8e50716feea8d902bf0e178246ab52b768a0182ada056227cb3520d22c5a22ad
- Stage5 SHA256: 9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712e406dcf02b
- Stage6 SHA256: 1c66f6f8d1a029266e5a637bdb4d6f49881988bf16462d2c3fbc09cd704ecbd
- Taxonomy SHA256: 374b5ca004933e794a798ff83bc2219538b3b2623d01fdd3e3c30dc413d2227e
- Calibration JSON SHA256: 6eab358dda1eb85ae09b05b6d5bb1cb17cf1ed6086259f9ab162d1b515f9596c
- Frozen calibration config SHA256: ef41dc83708a5b9b9c8dd9e02b65ba6f306a8d9c2a2bdfb126359d4f5beea799

Final result file:
C:\NOVEL_IDS_runs\step2_ple_C_seed43_independent_test\results.json

Result JSON SHA256 after supported-class macro-average correction:
B9B1D1530FEABD4C9DBFA9D8F48D8332381CD1A6608E308BA036ED37239D04A1

Row-level predictions:
- predictions/nsl_kdd_test_independent_predictions.csv
- predictions/unsw_nb15_test_independent_predictions.csv

The 12x12 unified confusion matrix, per-dataset native confusion matrices, binary confusion matrices, decision counts, risk-coverage points, and full per-class precision/recall/F1/support are in results.json.

## Decision

The validation gate is passed, but the post-hoc independent-test comparison is lower than the original primary result on all three pooled metrics shown above. Keep the original primary model as the default reference. Do not tune PLE C against this test set. PLE C remains an experimental candidate pending a future pre-registered evaluation on a genuinely unseen dataset or future collection.

The standard inference API has not yet been updated to load this experimental PLE checkpoint; this evaluation used the dedicated experimental PLE inference path.
