# Task 1 — Saved Results Metric Audit
Date: 2026-12-24
Status: VERIFIED for the archived primary-model independent-test prediction files.

## Method
Metrics were recalculated from the archived prediction CSVs only:
- Ground truth: `true_family`
- Prediction: `predicted_family`
- Accuracy: exact-match fraction
- Macro-F1: unweighted mean over classes with at least one true row in that dataset's evaluation partition (zero-support classes excluded, matching the saved evaluator convention)
- Weighted-F1: support-weighted F1
- ROC-AUC: one-vs-rest AUC computed from the saved `prob_<class>` columns, averaged over classes with positive true support.

No source test CSV/TXT rows were opened for this recalculation. The saved prediction files were checked against the SHA-256 values recorded in the phase-C results JSON.

## Verified primary-model metrics

| Dataset | Rows | Accuracy | Macro-F1 | Weighted-F1 | Macro ROC-AUC OVR |
|---|---:|---:|---:|---:|---:|
| NSL-KDD independent | 21,880 | 78.967093% | 62.727350% | 76.512405% | 0.945972923 |
| UNSW-NB15 independent | 73,791 | 76.169181% | 46.081579% | 78.665081% | 0.964292166 |

Rounded values match the report's Section 11.2:
- NSL-KDD: 78.9671% accuracy, 62.7273% macro-F1, 76.5124% weighted-F1, ROC-AUC 0.945973.
- UNSW-NB15: 76.1692% accuracy, 46.0816% macro-F1, 78.6651% weighted-F1, ROC-AUC 0.964292.

## Source artifacts and integrity

| Dataset | Prediction artifact | SHA-256 |
|---|---|---|
| NSL-KDD | `C:\NOVEL_IDS_runs\phaseC_recovery_20261126\predictions\nsl_kdd_test_independent_primary.csv` | `7c97977a4652170e2acc38bd652322daadd129bf44c927aab5918fff2a9e3252` |
| UNSW-NB15 | `C:\NOVEL_IDS_runs\phaseC_recovery_20261126\predictions\unsw_nb15_test_independent_primary.csv` | `99049146f4498a1a91f0d8c060522baffaf00f43e514e959c021c503f6463da1` |

The computed hashes exactly match `prediction_sha256` in:
`C:\NOVEL_IDS_runs\phaseC_recovery_20261126\results.json`.

The same results JSON contains the saved metrics and the per-class one-vs-rest AUC values. The primary checkpoint and evaluation inputs are tied to the pre-test freeze manifest at:
`C:\NOVEL_IDS_runs\phaseC_recovery_20261126\freeze_manifest.json`
whose status is `PRE_TEST_FROZEN`.

## Resolution of the 78.4872% discrepancy

The value 78.4872% is not the primary NOVEL-IDS NSL-KDD accuracy in the saved phase-C evaluation. The exact value 0.7848720292504571 is recorded at:
`datasets.nsl_kdd.test_independent.baselines.unified.HGB_seed42.accuracy`
in `phaseC_recovery_20261126\results.json`.

The primary NOVEL-IDS NSL-KDD accuracy is 0.7896709323583181 (78.9671%). Therefore, Section 9.4 appears to have copied the unified HGB baseline accuracy into the NOVEL-IDS row. Recommended correction: change only the Section 9.4 NOVEL-IDS NSL-KDD accuracy to 78.9671%; retain 78.4872% for the HGB baseline. Keep Section 11.2's 78.9671% unchanged.

## Scope and exclusions
- The `step2_ple_C_seed43_independent_test` outputs were excluded from this primary-model audit. Their own results JSON labels that model post-hoc and warns that its test numbers are not an unbiased estimate.
- Full-test prediction CSVs were not used to calculate the independent-test figures.
- Original source test partitions remain closed; this audit reads only archived prediction CSVs and result/manifest metadata.
- AUC averages only classes with positive true support: five classes for NSL-KDD and ten for UNSW-NB15. Classes absent from a dataset's source label set are not included in that dataset's macro AUC.

## Task 1 conclusion
VERIFIED for the reported primary-model independent-test accuracy, macro-F1, weighted-F1 and ROC-AUC. The 78.4872% discrepancy is traced to the HGB baseline and is a report table attribution error, not a new NOVEL-IDS primary-model result.
