# NOVEL-IDS — Task 9 Final Submission Report
**Version:** 1.0 | **Date:** 26 December 2026
**Disposition: PARTIAL — original full-scope Task 9 is not complete.**

## 1. Executive summary
A frozen seed-43 NOVEL-IDS checkpoint was evaluated on five IoT-23v2 captures (19,864 rows) as an alternate-source, feature-only diagnostic. The prediction freeze preceded access to the IoT-23v2 truth labels for seed-43 scoring. Every row was classified as **Unfamiliar**, giving **0% accepted coverage**. A forced binary Normal/Malicious diagnostic was calculated after freeze, but it is not a 12-class result and is not the intended full Task 9 external-test result.

Seed-43 inference API replay matched the frozen output exactly. A separate same-researcher implementation independently rebuilt the per-capture scoring table and matched saved values. These checks support artifact integrity and reproducibility; they do not close the missing dataset, feature-map, taxonomy, multi-seed, or separate-student requirements.

## 2. Dataset and scope qualification
- Alternate evaluated source: **IoT-23v2**, five captures, 19,864 rows.
- Original planned external source: **ToN-IoT**.
- IoT-23v2 is a different dataset. It is supplementary evidence, not a silent replacement for ToN-IoT.
- Only five candidate input features were available; 73 of 78 frozen source slots were unavailable. Group-only descriptors do not establish semantic equivalence.
- A complete 12-class taxonomy mapping for IoT-23v2 was not established.
- Recovered ToN-IoT material is not a certified untouched blind final test: ground truth had been examined before inference, 20,546 exact signature overlaps with previously evaluated processed data were identified, and the remaining records cannot be presumed benign.

## 3. Frozen seed-43 diagnostic
| Measure | Result |
|---|---:|
| Rows | 19,864 |
| Captures | 5 |
| Forced binary accuracy | 0.4628977044 |
| Forced binary Macro-F1 | 0.4488707122 |
| Balanced accuracy | 0.5045865099 |
| ROC AUC | 0.4456356200 |
| Average precision | 0.4693424572 |
| Accepted rows | 0 / 19,864 |
| Selective coverage | 0% |
| Accepted-record error | Undefined (no accepted rows) |
| Decision status | All rows Unfamiliar |

Confusion matrix (true rows [Normal, Malicious], predicted columns [Normal, Malicious]):

|  | Predicted Normal | Predicted Malicious |
|---|---:|---:|
| True Normal | 3,013 | 8,607 |
| True Malicious | 2,062 | 6,182 |

The score is a forced binary Normal/Malicious diagnostic derived from frozen multiclass outputs. It is **not** 12-class Macro-F1 or an accepted-prediction score. ROC AUC and average precision use ranking score 1 − P(Normal). Since no rows were accepted, accepted-record error is undefined, not zero. Zero coverage must remain explicit.

## 4. Integrity and reproducibility
### Seed-43 API parity replay — PASS
All 19,864 feature-only rows were replayed through the original protected seed-43 inference API with the same checkpoint and recorded feature metadata. Row index, decision, predicted category, source branch, confidence, OOD score, best-guess probability and all 12 class probabilities matched exactly (maximum absolute numerical difference 0.0; NaN masks matched). Replay did not access truth labels.
- Frozen/replayed prediction SHA-256: `0bd1cb0e3fff7a8a98e856572821438b42dada875000e63d484452f011440c86`
- Checkpoint SHA-256: `349505b6ebae528246d72b66785b28e296ecdf4ccc6d775244005ae3fd5147c0`
- Feature metadata SHA-256: `fb3decdd02dc624f5990a25e020699e083ea56e9468a88bc6dd8e14a6ad14763`

### Row-level alignment audit — PASS
Prediction, truth and row-manifest capture IDs aligned row-by-row across all 19,864 rows; prediction timestamps matched the row manifest. Prediction hash matched the freeze manifest.

### Independent same-researcher scoring rebuild — PASS
An independent implementation rebuilt five per-capture metric rows directly from saved predictions and truth, without the original scoring functions. All five comparisons passed within absolute tolerance 1e-12. Rebuilt CSV SHA-256 matched the reference:
`c40c05b966a0e39ae958dc4d9d0e66be9ac35e1265de8089ae530e349c90c25e`.
This is a same-researcher independent-code rebuild; it does **not** satisfy the original separate-student reproduction requirement.

### Scoring implementation audit
No numerical contradiction was found in the saved confusion counts, aggregate metrics or per-capture calculations. This does not resolve dataset suitability, missing features, taxonomy mapping or blind-test requirements.

## 5. Seed sensitivity — exploratory only
Seed-42 and seed-44 inference outputs used the fixed seed-43 calibration thresholds. Both produced 19,864 Unfamiliar decisions and 0% coverage. Decision and source-branch agreement with seed-43 were 100%; top-class agreement was 98.3437% for seed-42 and 75.9867% for seed-44.

These are fixed-seed-43-calibration sensitivity diagnostics, not independently calibrated multi-seed external evaluations. They are not fresh blind-holdout evaluations because IoT-23v2 truth labels had already been opened for the earlier seed-43 scoring. An isolated allowlisted loader also deviated from the protected API's single-checkpoint restriction. Do not promote these runs to official multi-seed results or claim the required five paired differences and 95% interval.

## 6. Original Task 9 requirement disposition
| Requirement | Status | Limitation |
|---|---|---|
| Freeze settings, thresholds, seeds, labels and scoring rules | PARTIAL | Seed-43 alternate diagnostic frozen; complete original ToN-IoT plan not evidenced. |
| Reserved ToN-IoT records | NOT MET | No certified untouched blind ToN-IoT final test. |
| Freeze planned predictions before label access | PARTIAL | Seed-43 IoT-23v2 predictions frozen before truth access; not the original full plan. |
| Forced Macro-F1, coverage and accepted error | PARTIAL | Binary diagnostic only; 0% coverage; accepted error undefined; no full 12-class result. |
| Five paired differences and 95% interval | NOT MET | No authorized independently evaluated multi-seed blind-test results. |
| Another student rebuilds a table | NOT MET | Same-researcher rebuild only. |
| Metric audit, split, feature map and label map | PARTIAL | Supporting audits exist; complete 12-class feature/taxonomy mapping does not. |
| Per-row predictions for every model/target/seed | PARTIAL | Alternate-source outputs exist; full planned matrix is absent. |
| Matrices, curves, timings, versions and rebuild command | PARTIAL | Diagnostic artifacts exist, not the complete original set. |
| Final labels used only for scoring | PARTIAL | Seed-43 alternate freeze preceded scoring; later exploratory seeds were not fresh blind evaluations. |
| Same scoring rules; preserve zero coverage | PARTIAL | Available diagnostic audited; full planned model matrix absent. |
| Optional target adaptation | NOT RUN / OPTIONAL | Optional unless an adaptation claim is made. |

## 7. Task 8 performance context
Task 8 runtime benchmarking used a 5,000-row CIC-IDS2017 development sample on CPU; the CIC mapping remains a candidate and no independent test partition was loaded. Full NOVEL-IDS median end-to-end inference time was 16.5656 s, throughput 301.8 rows/s, single-row latency 645.272 ms, peak inference RSS 2,081.6 MiB. This does not resolve Task 9 external schema, taxonomy, blind-test or multi-seed limitations.

## 8. Evidence locations
- Verified handoff ZIP: `C:\NOVEL_IDS_runs\TASK9_FINAL_HANDOFF_V8_20261226.zip`
- V8 ZIP SHA-256: `D10DE6764E2D26E94F67338B7FEBAE66E9A371D59B7AB42B34FA6C866A442C93`
- Close-out: `C:\NOVEL_IDS_runs\TASK9_SOLE_RESEARCHER_REBUILD_V1_20261225\NOVEL_IDS_TASK9_FINAL_CLOSEOUT_STATUS_V1_20261226.md`
- Original-spec crosswalk: `C:\NOVEL_IDS_runs\TASK9_SOLE_RESEARCHER_REBUILD_V1_20261225\TASK9_ORIGINAL_SPEC_CLAUSE_CROSSWALK_V1_20261226.md`
- Scoring audit: `C:\NOVEL_IDS_runs\TASK9_SOLE_RESEARCHER_REBUILD_V1_20261225\TASK9_SCORING_IMPLEMENTATION_AUDIT_V1_20261226.md`
- Report consistency audit: `C:\NOVEL_IDS_runs\TASK9_SOLE_RESEARCHER_REBUILD_V1_20261225\TASK9_REPORT_CONSISTENCY_AUDIT_V1_20261226.md`
- Scope decision memo: `C:\NOVEL_IDS_runs\TASK9_SOLE_RESEARCHER_REBUILD_V1_20261225\TASK9_SCOPE_DECISION_MEMO_V1_20261226.md`

## 9. Recommended final wording
> Task 9 is partially complete. A frozen seed-43 NOVEL-IDS checkpoint was evaluated on an alternate IoT-23v2 feature-only diagnostic set, and prediction replay, row-level alignment, scoring implementation, and same-researcher independent scoring rebuild were verified. All 19,864 rows were rejected as Unfamiliar, yielding 0% accepted coverage; forced binary Normal/Malicious Macro-F1 was 0.44887. This is supplementary evidence, not a 12-class ToN-IoT external-test result. The original full-scope Task 9 remains incomplete because a certified blind ToN-IoT holdout, complete feature/taxonomy mapping, authorized multi-seed paired evaluation, and separate-student reproduction are not evidenced.

Do not state Task 9 is fully complete; do not relabel IoT-23v2 as ToN-IoT; do not describe seed-42/44 as official independent multi-seed evaluations; and do not replace undefined accepted-record error with zero.
