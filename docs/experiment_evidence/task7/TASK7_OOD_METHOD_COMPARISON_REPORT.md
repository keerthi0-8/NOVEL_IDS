# Task 7 — unknown-family OOD method comparison

Status: DEVELOPMENT EVALUATION COMPLETE for the ToN-IoT Injection family. This is not the Task 2 raw-PCAP external test.
- Known validation: 58,073 pooled NSL-KDD and UNSW-NB15 source validation rows (24,317 benign; 33,756 known attack).
- Withheld unknown family: ToN-IoT injection, 20,000 rows, 19,849 unique model-input profiles.
- The complete injection family is absent from the 12-class taxonomy and all source training/model-selection/threshold-fitting inputs. It is used only for unknown-family development evaluation.
- Thresholds for every score are fitted on known source validation only. No injection labels/features were used to set thresholds.

## Known-validation thresholds
- max_softmax_unfamiliar_p05: 0.3602657
- max_softmax_uncertain_p10: 0.4256907
- confidence_uncertain_p10: 0.4256907
- energy_unfamiliar_p95: -3.870538
- mahalanobis_unfamiliar_p95: 115.0113
- combined_unfamiliar_p95: 1.367584

## Method results
### max_softmax
- Unknown-family AUROC: 0.8050
- Unknown Unfamiliar detection: 2.28%; total rejection including Uncertain: 23.04%
- Known-traffic Unfamiliar FPR: 4.98%
- Benign false rejections: 60/24317 (0.25%)

### energy
- Unknown-family AUROC: 0.8803
- Unknown Unfamiliar detection: 57.77%; total rejection including Uncertain: 58.31%
- Known-traffic Unfamiliar FPR: 5.00%
- Benign false rejections: 72/24317 (0.30%)

### mahalanobis
- Unknown-family AUROC: 1.0000
- Unknown Unfamiliar detection: 100.00%; total rejection including Uncertain: 100.00%
- Known-traffic Unfamiliar FPR: 5.00%
- Benign false rejections: 1400/24317 (5.76%)

### combined
- Unknown-family AUROC: 1.0000
- Unknown Unfamiliar detection: 100.00%; total rejection including Uncertain: 100.00%
- Known-traffic Unfamiliar FPR: 5.00%
- Benign false rejections: 978/24317 (4.02%)

## Decision counts by group
### max_softmax
- benign: Normal=22655, Known attack=1602, Uncertain=49, Unfamiliar=11
- known_attack: Normal=396, Known attack=27612, Uncertain=2868, Unfamiliar=2880
- withheld_unknown: Normal=4047, Known attack=11346, Uncertain=4151, Unfamiliar=456

### energy
- benign: Normal=22655, Known attack=1590, Uncertain=56, Unfamiliar=16
- known_attack: Normal=394, Known attack=27509, Uncertain=2966, Unfamiliar=2887
- withheld_unknown: Normal=4047, Known attack=4290, Uncertain=110, Unfamiliar=11553

### mahalanobis
- benign: Normal=21399, Known attack=1518, Uncertain=59, Unfamiliar=1341
- known_attack: Normal=380, Known attack=26079, Uncertain=5734, Unfamiliar=1563
- withheld_unknown: Normal=0, Known attack=0, Uncertain=0, Unfamiliar=20000

### combined
- benign: Normal=21856, Known attack=1483, Uncertain=45, Unfamiliar=933
- known_attack: Normal=361, Known attack=25976, Uncertain=5448, Unfamiliar=1971
- withheld_unknown: Normal=0, Known attack=0, Uncertain=0, Unfamiliar=20000

## Protocol limitations and provenance
- ToN-IoT input is a processed network-flow sample without timestamp or capture ID. This is family-level development evidence, not whole-capture test provenance.
- The inference API reports a combined OOD score; the evaluation wrapped its existing combiner during prediction to capture the exact selected-branch energy and Mahalanobis inputs, then checked recomputed combined-score parity.
- The 38 documented ToN feature columns were used. Endpoint IP/port identifiers and labels were excluded from model input.
- All ToN rows were normalized using the API's documented unsupervised Option A target normalization. The family labels were not used in normalization or threshold fitting.
- The frozen primary checkpoint and all Stage5/Stage6 protected files were read-only. No external test partition was loaded.

## Outputs
- TASK7_OOD_METHOD_COMPARISON_RESULTS_V1.json
- TASK7_ALL_GROUP_SCORES_AND_DECISIONS_V1.csv
- TASK7_RISK_COVERAGE_CURVE_V1.csv
- TASK7_RISK_COVERAGE_V1.png
