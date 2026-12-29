# Task 7 — final closeout (V1)

Status: COMPLETE for the family-level ToN-IoT unknown-attack development evaluation. The Task 2 independent raw-PCAP external test remains separately blocked.

## Protocol
- Withheld family: ToN-IoT injection, all 20,000 rows in the available processed network-flow sample. It is not one of the 12 unified taxonomy classes.
- 19,849 unique model-input profiles; 63 repeated feature groups; 214 rows in repeated groups.
- All injection-family rows are used only as unknown-family evaluation. None enter training, model selection, or threshold fitting.
- Known traffic is 58,073 source-validation rows: 24,317 benign and 33,756 known attacks. Thresholds are fitted only on these known rows.
- Four methods compared: max-softmax confidence, energy, Mahalanobis, and combined energy+Mahalanobis. Decision counts, AUROC, benign false rejections, and risk-coverage curves are recorded.

## Main findings at approximately 5% known-validation unfamiliar FPR
- max_softmax: unknown-family AUROC 0.8050; unknown Unfamiliar detection 2.28%; benign false rejections 60/24,317 (0.25%).
- energy: unknown-family AUROC 0.8803; unknown Unfamiliar detection 57.77%; benign false rejections 72/24,317 (0.30%).
- mahalanobis: unknown-family AUROC 1.0000; unknown Unfamiliar detection 100.00%; benign false rejections 1400/24,317 (5.76%).
- combined: unknown-family AUROC 1.0000; unknown Unfamiliar detection 100.00%; benign false rejections 978/24,317 (4.02%).

## Interpretation
- Maximum-softmax confidence alone is weak for this unknown family (2.28% Unfamiliar detection at 5% known FPR).
- Energy gives a middle trade-off (57.77% detection; 0.30% benign false rejections).
- Mahalanobis and the combined score detect all 20,000 injection rows at the selected thresholds, but benign false rejections rise to 5.76% and 4.02%, respectively.
- The combined score is the best unknown-recall result in this single-family development test, but it is not a free improvement: its benign rejection cost must be reported. Do not tune thresholds against this withheld family.

## Limitations
- ToN-IoT processed sample has no timestamp or capture ID. This is a complete family within the available sample, not a whole-capture or independent raw-PCAP evaluation.
- The family was not used in source training, model selection, or threshold fitting; ToN metadata/feature onboarding is documented separately.
- One unknown family is not sufficient to claim general unknown-attack performance across all families.
- No independent external test partition was loaded.

## Artifacts
- TASK7_HELDOUT_INJECTION_SPLIT_MANIFEST_V1.json
- TASK7_OOD_METHOD_COMPARISON_RESULTS_V1.json
- TASK7_ALL_GROUP_SCORES_AND_DECISIONS_V1.csv
- TASK7_RISK_COVERAGE_CURVE_V1.csv
- TASK7_RISK_COVERAGE_V1.png
- TASK7_FINAL_VALIDATION_V1_20261224.json
