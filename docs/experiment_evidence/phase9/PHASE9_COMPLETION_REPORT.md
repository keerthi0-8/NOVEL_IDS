# NOVEL-IDS Phase 9 Completion Report
Date: 29 December 2026 (local time)

## Execution status
- Validation-v4: PASS at 2026-12-29 16:30:16 +05:30.
- Test evaluation: PHASE9_TEST_EVALUATION_COMPLETE at 2026-12-29 16:33:48 +05:30.
- Evaluator: novel_ids_experimental/improve/phase9_eval.py
- Evaluator SHA-256: d059f7c76734d305d389ae17a339851a3030bfeeac3689ee337060d5efa0e15e (read-only).
- Validation gate: C:\NOVEL_IDS_runs\phase9_eval_20261229\validation_v4\validation_gate.json — VALIDATION_GATE_PASS.
- Test output: C:\NOVEL_IDS_runs\phase9_eval_20261229\test_retry3\.

## Validation gate evidence
- 44 frozen/checkpoint/schema artifacts verified.
- Synthetic checks: 6/6 passed.
- Primary and G1 full/FAR validation parity checks passed for NSL-KDD and UNSW-NB15.
- G1 mean FAR validation macro-F1: 78.7308%; mean FAR macro-recall: 78.6713%.
- Test feature arrays were not loaded and test metrics were not computed in validation-v4.

## Independent-test evaluation
| Dataset | Rows | Primary accuracy | Primary macro-F1 | G1 accuracy | G1 macro-F1 |
|---|---:|---:|---:|---:|---:|
| NSL-KDD | 21,880 | 78.9625% | 62.7170% | 77.4771% | 60.6514% |
| UNSW-NB15 | 73,791 | 76.1963% | 46.1002% | 74.0239% | 51.2120% |
| Pooled | 95,671 | 76.8289% | 47.6757% | 74.8137% | 50.2461% |

Additional pooled weighted F1:
- Primary: 77.6920%.
- G1: 76.1167%.

Selective results:
- Primary coverage: 84.2241%; selective accuracy: 82.8737%.
- G1 coverage: 84.5972%; selective accuracy: 80.4362%.

## Prediction durability and hashes
- Raw prediction manifest status: RAW_PREDICTIONS_SAVED_BEFORE_METRICS.
- 18 prediction/probability/score arrays are listed in the raw manifest.
- Raw manifest SHA-256: 89eaa1ba288e183c60f5c3a5611f070bf5c0a1e39b6695445640f7739e78ae0f.
- Metrics JSON SHA-256: b0ef7fe5fda0f06aac125921458c635972301f6866deb7f1e53680d0b971a038.
- Metrics file: test_retry3/phase9_metrics.json.
- Output folder contains 32 files (about 76.49 MiB).

## Interpretation and limitations
- The primary pooled result (76.8289% accuracy, 47.6757% macro-F1) differs from the previously saved baseline values (76.8091%, 47.6658%) by +0.019824 and +0.009861 percentage points respectively. The evaluator labels the saved baseline provenance as not fully reconciled; these tiny differences are not evidence of a meaningful improvement.
- G1 was selected using validation rules, but it was developed after the primary model's test results had been seen. Its independent-test metrics are therefore post-selection evidence, not an unbiased or untouched-holdout estimate. Keep this caveat with every presentation of G1 test metrics.
- The Phase C test results and primary prediction CSVs were opened on 23 December 2026. This evaluation is not a blind or untouched holdout. No thresholds, weights, temperature, or calibration were changed after test predictions.
- Neither model reaches 90% pooled accuracy or 90% pooled macro-F1. Phase 9 does not establish a 90% performance claim.

## Preservation and execution notes
- Frozen Phase 3 models, Stage 5/6 snapshots, primary checkpoint, taxonomy, and datasets were not modified.
- No package was installed; no Git commit or push was made.
- The old failed-attempt folders and logs were retained. The successful output is isolated in test_retry3.
- End-of-run resource snapshot: 57.83 GiB free C: disk, 5.49 GiB free RAM, 166 MiB GPU memory used.
