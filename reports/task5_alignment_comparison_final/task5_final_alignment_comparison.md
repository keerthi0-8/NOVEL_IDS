# Task 5 final alignment comparison

## Objective
Compare alignment-off, ordinary unweighted CORAL, and compatibility-weighted CORAL using existing verified evidence and safely executable validation experiments. Preserve closed test partitions and distinguish attack classification from source identification.

## Methodology and reproducibility
The audit inspected repository specifications, progress/decision records, Stage8 implementation, runner setup, configs, notebooks, saved validation summaries, and saved test report text. No new training or evaluation was started because the current workspace lacks repository-local `data/` and the runner's hash-pinned frozen Stage5/Stage6 checkpoints. No test data was accessed. Exact implementation semantics and required configuration are in `task5_experiment_configurations.md`.

All comparable Macro-F1 numbers below are from the existing Stage8 source-validation protocol on NSL-KDD and UNSW-NB15. The pooled score is the equal-weight average of the two dataset Macro-F1 values per seed, averaged across the three recorded seeds.

## Comparison

| Method | Implementation | Experiment status | Dataset | Evaluation split | Seeds | Macro-F1 mean | Macro-F1 SD | Source ID accuracy | Source ID balanced accuracy | Source ID ROC-AUC | Evidence | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Alignment-off | Yes | Existing validation experiment | NSL-KDD, UNSW-NB15 | Source validation | 3 (42–44) | 0.73994750 | NOT AVAILABLE for pooled score | NOT AVAILABLE per method | NOT AVAILABLE per method | NOT AVAILABLE per method | `PROGRESS.md`; `docs/DECISION_RECORD.md` | Dataset Macro-F1: NSL mean 0.93311261, SD 0.02082176; UNSW mean 0.54678238, SD 0.01299701. |
| Ordinary unweighted CORAL | Yes, `full_alignment` mode; not exposed by runner | No verified experiment | NOT AVAILABLE | NOT AVAILABLE | 0 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | `src/novel_ids/alignment/stage8.py`; `scripts/run_stage7_11_experiment.py` | Unit weights reduce weighted covariance to ordinary covariance. Run blocked by missing frozen inputs and data. |
| Compatibility-weighted CORAL | Yes | Existing validation experiment | NSL-KDD, UNSW-NB15 | Source validation | 3 (42–44) | 0.73363581 | NOT AVAILABLE for pooled score | NOT AVAILABLE per method | NOT AVAILABLE per method | NOT AVAILABLE per method | `PROGRESS.md`; `docs/DECISION_RECORD.md`; `docs/APPROVALS_2026-11-26.md` | lambda=0.05. Dataset Macro-F1: NSL mean 0.92040215, SD 0.01368113; UNSW mean 0.54686947, SD 0.01806564. |

Alignment-off’s recorded pooled mean is 0.00631169 higher. This descriptive difference is not a significance claim. Accuracy, precision, and recall for these validation runs are NOT AVAILABLE in the inspected aggregate records. Existing saved source-test attack-classification metrics for alignment-off are separate closed evidence and are not combined with this validation comparison.

## Seed-wise and five-seed comparison
The target is seeds 42–46. Existing experiments provide seeds 42, 43, 44 for alignment-off and compatibility-weighted CORAL. Exact weighted seed scores are 0.72995713, 0.7381580062, and 0.7327922916. Exact alignment-off seed score is available for seed 42 only (0.73723568); seed 43/44 are part of the aggregate but are not printed in repository-local evidence. No runs exist for 45/46 in the evidence inspected. Ordinary CORAL has no run. The seed-wise CSV marks every missing measurement explicitly. No five-seed claim is made.

## Source identification
The existing dataset-identity probe reports validation accuracy 0.997055, balanced accuracy 0.996782, and ROC-AUC 0.999985 on frozen shared representation `Z_s`. It is distinct from attack classification. Since `Z_s` is upstream of Stage8, this primary-checkpoint probe is a common frozen-representation diagnostic, not three method-specific or five-seed comparisons. The requested method-specific source-identification comparison remains unavailable.

## Findings and limitations

- Alignment-off and compatibility-weighted CORAL have three-seed validation evidence.
- Ordinary unweighted CORAL is correctly represented by the `full_alignment` code mode but has no verified experiment.
- No five-seed results exist for any method.
- Per-method source-identification scores are unavailable.
- New validation runs were blocked by absent local data and absent frozen Stage5/Stage6 checkpoints at runner-configured paths. The project protocol cannot be reproduced safely with substitutions.
- Existing source-test partitions remain closed; their saved report text was not used for method selection or tuning.

Task 5 is **partially complete**: existing results are organized and the ordinary-CORAL implementation is verified, but the experiment matrix cannot be completed in this workspace without the protocol’s frozen inputs, and source identification is not available per method.

## Deliverables

- `reports/task5_alignment_comparison_final/task5_final_alignment_comparison.md`
- `reports/task5_alignment_comparison_final/task5_final_alignment_comparison.csv`
- `reports/task5_alignment_comparison_final/task5_final_seed_wise_results.csv`
- `reports/task5_alignment_comparison_final/task5_source_identification_comparison.csv`
- `reports/task5_alignment_comparison_final/task5_experiment_configurations.md`
- `reports/task5_alignment_comparison_final/task5_evidence_and_limitations.md`
