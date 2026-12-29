# Task 6 — final closeout report (V3)

Status: COMPLETE for the Task 6 development/validation experiments. All comparisons are validation-only; no independent external test partition was loaded or scored.

## Checklist evidence
- Most frequent H0 wrong prediction for UNSW_Analysis: UNSW_Exploits (191/361); next DoS (67).
- Most frequent H0 wrong prediction for UNSW_Backdoor: UNSW_Exploits (176/293); next DoS (66).
- Inspected raw labels and raw source feature values for all 361 Analysis and 293 Backdoor validation rows, alongside saved predictions from H0/H3 gamma 2 across seeds 42/43/44.
- All 78 missing-feature mask slots were zero for these validation rows; missing-feature absence is not a differentiating factor in these observed errors.
- Counted benign false alarms for all six matched loss runs; full per-seed confusion matrices and class precision/recall/F1/class counts are saved.

## Controlled comparison
Three paired seeds (42, 43, 44), identical initialization, feature cache, deterministic minibatch draws, optimizer, learning rate, 5,000 steps, class weights, and validation/temperature-calibration procedure.
- Control: approved class-weighted cross-entropy.
- Treatment: gamma=2 focal loss with the exact same class weights and weight-normalized reduction, sum(w_y*(1-p_t)^2*CE)/sum(w_y).
- The treatment's gamma=0 limit therefore matches the weighted-CE reduction (with zero label smoothing).

## Aggregate UNSW-NB15 validation results
- accuracy: CE 0.80569 (SD 0.00316); focal 0.80598 (SD 0.00103); paired mean delta +0.00029.
- macro_f1: CE 0.55592 (SD 0.01385); focal 0.55418 (SD 0.00730); paired mean delta -0.00174.
- weighted_f1: CE 0.79158 (SD 0.00681); focal 0.79097 (SD 0.00361); paired mean delta -0.00061.
- normal_far: CE 0.11511 (SD 0.03541); focal 0.11866 (SD 0.02623); paired mean delta +0.00356.

## Target classes and benign false alarms
- UNSW_Analysis: CE P/R/F1 0.3849/0.2133/0.2668; focal P/R/F1 0.3594/0.2179/0.2658.
- UNSW_Backdoor: CE P/R/F1 0.5157/0.1217/0.1969; focal P/R/F1 0.5353/0.1160/0.1907.
- DoS: CE P/R/F1 0.4114/0.1271/0.1791; focal P/R/F1 0.4153/0.1042/0.1615.
- Normal: CE P/R/F1 0.9368/0.8849/0.9093; focal P/R/F1 0.9411/0.8813/0.9098.
- Seed 42 benign false alarms: CE 1690/10871 (15.55%); focal 1613/10871 (14.84%).
- Seed 43 benign false alarms: CE 970/10871 (8.92%); focal 1073/10871 (9.87%).
- Seed 44 benign false alarms: CE 1094/10871 (10.06%); focal 1184/10871 (10.89%).

## Conclusion
- Matched-weight focal loss did not improve mean macro-F1: paired mean delta is negative (see exact value above).
- Mean UNSW_Analysis recall rises only slightly; UNSW_Backdoor recall falls; DoS recall falls more noticeably.
- Mean benign false-alarm rate is higher under focal loss. Seed-wise macro-F1 effects are mixed rather than consistently positive.
- Therefore focal loss is not selected as an improvement over the current class-weighted cross-entropy baseline in this Task 6 comparison. Keep the current class-weighted loss as the reference; do not claim focal-loss superiority.
- This conclusion is limited to the stated development/validation split and three paired seeds; it is not an external-test claim.

## Artifacts
- Row-level target-class audit: TASK6_UNSW_ANALYSIS_BACKDOOR_ROW_LEVEL_VALIDATION_AUDIT_V1_20261224.csv
- Benign false-alarm row audit: TASK6_UNSW_NORMAL_FALSE_ALARM_ROWS_V1_20261224.csv
- Initial six-run per-class metrics: TASK6_PAIRED_VALIDATION_METRICS_AND_ROW_AUDIT_V1_20261224.json
- Feature/missingness analysis: TASK6_ERROR_FEATURE_AND_MISSINGNESS_DIAGNOSTICS_V1_20261224.md
- Error transitions: TASK6_CLASS_ERROR_TRANSITIONS_V1_20261224.md
- Controlled run metrics and confusion matrices: TASK6_CONTROLLED_FOCAL_MATCHED_WEIGHTS_METRICS_V1_20261224.json
- Controlled run outputs/checkpoints/probabilities: C:\NOVEL_IDS_runs\TASK6_CONTROLLED_FOCAL_MATCHED_WEIGHTS_20261224
- Controlled runner: TASK1_TASK2_AUDIT_20261224\run_task6_controlled_focal_matched_weights_v1.py

Protected source files and prior checkpoints were not modified. All new outputs are isolated under C:\NOVEL_IDS_runs.
