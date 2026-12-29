# NOVEL-IDS Task 9 — IoT-23v2 Alternate External Evaluation
Date: 25 December 2026
Status: PARTIAL — one frozen seed-43 external diagnostic completed; five-seed final comparison remains incomplete.

## 1. Scope and dataset identity
This report records an alternate external-capture evaluation using IoT-23 version 2. It is **not ToN-IoT** and must not be labelled as ToN-IoT. The five selected capture groups contain 19,864 Zeek connection rows. Their packet/flow provenance and cross-capture duplicate audit are retained in the Task 2 IoT-23v2 pilot package.

The evaluation is bounded to the available IoT-23v2 capture set. It does not claim that this dataset replaces the originally specified ToN-IoT final test.

## 2. Frozen model and decision settings
- Model: NOVEL-IDS primary Stage 7–11 compatibility-weighted CORAL checkpoint, seed 43.
- Checkpoint: `C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed43\best.pt`
- Checkpoint SHA-256: `349505b6ebae528246d72b66785b28e296ecdf4ccc6d775244005ae3fd5147c0`
- Stage 5 SHA-256: `9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712e406dcf02b`
- Stage 6 SHA-256: `1c66f6f8d1a029266e5a637b5db4d6f49881988bf16462d2c3fbc09cd704ecbd`
- Temperature: 0.9438661933
- OOD threshold: 1.3676080704
- Confidence threshold: 0.4274565279
- Prediction device: CPU.
- No checkpoint, threshold, taxonomy, or scoring rule was changed during this evaluation.

## 3. Input and prediction freeze
- Rows: 19,864.
- Supplied features: proto, service, duration, src_bytes, dst_bytes.
- Available feature identities: 5.
- Frozen 78-slot model input schema not reconstructed; onboarding reports 78 source slots unavailable.
- Prediction freeze manifest records `labels_accessed: false`.
- Predictions were written and hashed before the label file was opened for scoring.
- Prediction file SHA-256 (features-only): `0bd1cb0e3fff7a8a98e856572821438b42dada875000e63d484452f011440c86`
- Prediction-plus-capture-manifest SHA-256: `145fb108cfb66e502b055557e8fe4c8965deaaf6a96e28ea9b7a7569aec91683`
- Prediction freeze manifest SHA-256: `41ebdd85c12b1e82e2c418941e13dda621e75a3f65e7fb9f412e436e74e0d09a`
- Ground-truth label SHA-256: `c2142a234e58dba59ef6f613269d5d38ee5a5d742f3eecd0223a3e68b7e20587`

## 4. External prediction results
Every row was rejected as Unfamiliar.

| Decision | Rows | Share |
|---|---:|---:|
| Unfamiliar | 19,864 | 100.00% |
| Uncertain | 0 | 0.00% |
| Accepted | 0 | 0.00% |

- Accepted coverage: **0%**.
- Accepted-record error rate: **undefined** because no records were accepted.
- Benign false rejections: 11,620.
- Malicious rows rejected as Unfamiliar: 8,244.

## 5. Coarse forced-best-guess diagnostic
The public coarse labels were normalized as Benign → Normal and Malicious → Malicious. The forced prediction diagnostic maps best_guess_class == Normal to Normal and all other best guesses to Malicious. This bypasses the rejection gate and is **not accepted selective-classifier performance**.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.593695 | 0.259294 | 0.360946 | 11,620 |
| Malicious | 0.418013 | 0.749879 | 0.536795 | 8,244 |
| **Macro-F1** | | | **0.448871** | **19,864** |

Forced binary accuracy: 0.462898 (46.29%). This is not the 12-class NOVEL-IDS macro-F1. The detailed IoT-23 labels (C&C, C&C-Torii, FileDownload and C&C-FileDownload) are not mapped to the frozen 12-class taxonomy; no unsupported class mapping was invented.

## 6. Per-capture results
| Capture | Rows | Benign | Malicious | Forced binary Macro-F1 | Forced accuracy | Accepted coverage |
|---|---:|---:|---:|---:|---:|---:|
| benign_capture4 | 452 | 452 | 0 | 0.376552 | 0.603982 | 0% |
| benign_capture5 | 1,374 | 1,374 | 0 | 0.255285 | 0.342795 | 0% |
| malware_capture20 | 3,209 | 3,193 | 16 | 0.061875 | 0.065129 | 0% |
| malware_capture42 | 4,426 | 4,420 | 6 | 0.321492 | 0.469047 | 0% |
| malware_capture8 | 10,403 | 2,181 | 8,222 | 0.372141 | 0.592714 | 0% |

Accepted-record error is undefined for every capture because each capture has zero accepted rows.

## 7. Independent results-table rebuild
A second implementation using only Python's standard-library CSV reader and explicit confusion counts independently rebuilt the five-capture table. It did not import pandas or reuse the original scoring functions.

- Rebuilt rows: 19,864.
- Rebuilt capture groups: 5.
- Comparison result: PASS.
- All five capture-level counts and metrics matched the original table within absolute tolerance 1e-12.

Rebuild command:
`C:\NOVEL_IDS_Project\.venv\Scripts\python.exe C:\NOVEL_IDS_runs\TASK2_ALT_SOURCE_STAGING_20261225\IOT23V2_CAPTURE_PILOT\rebuild_task9_table_independent.py`

## 8. Five-seed paired comparison — outstanding
The Task 9 specification requires five paired differences and a 95% confidence interval. These cannot be computed from the currently approved model set:
- The inference API enforces the approved seed-43 primary checkpoint SHA-256.
- An attempt to load the seed-42 Stage 7–11 checkpoint was rejected by the API's checkpoint-hash guard.
- Seed 44 was not attempted after the seed-42 rejection halted the run.
- No checkpoint-hash guard was bypassed, and no protected model code or checkpoint was modified.
- The current Task 9 evaluation therefore contains one authorized model seed, not five.

The five-seed paired differences and 95% interval are **not reported**. They must not be estimated from five captures or from repeated inference runs; those are not five independent model seeds.

## 9. Completion decision
Completed:
1. Frozen seed-43 prediction artifact and hash manifest.
2. Post-freeze coarse binary scoring.
3. Accepted coverage and accepted-error handling.
4. Five per-capture result rows.
5. Independent table rebuild with matching results.

Still incomplete:
1. Full 78-slot feature compatibility or an explicitly approved reduced-input evaluation protocol.
2. Five verified, consistently defined model seeds and their frozen checkpoint/pairing manifest.
3. Five paired differences and 95% confidence interval.
4. Full 12-class external Macro-F1; unavailable because detailed labels do not map to the frozen taxonomy.
5. Independent collaborator rebuild (the automated independent implementation is complete; a separate student's rebuild has not been recorded).

**Disposition: Task 9 is PARTIAL, not complete.** The seed-43 IoT-23v2 result is a valid, frozen alternate-dataset rejection/compatibility diagnostic. It is not evidence of successful accepted external classification and does not satisfy the five-seed final comparison.

## 10. Evidence paths
Root:
`C:\NOVEL_IDS_runs\TASK9_IOT23V2_EXTERNAL_TEST_20261225`

Scoring:
`C:\NOVEL_IDS_runs\TASK9_IOT23V2_EXTERNAL_TEST_20261225\postfreeze_scoring_v3`

Key files:
- `TASK9_IOT23V2_POSTFREEZE_SCORING_V1.json`
- `TASK9_PER_CAPTURE_BINARY_RESULTS_V1.csv`
- `TASK9_PER_CAPTURE_BINARY_RESULTS_INDEPENDENT_V1.csv`
- `TASK9_INDEPENDENT_REBUILD_AUDIT_V1.json`

Original Task 9 pre-test candidate and blocker evidence remains preserved under:
`C:\NOVEL_IDS_runs\TASK1_TASK2_AUDIT_20261224`
