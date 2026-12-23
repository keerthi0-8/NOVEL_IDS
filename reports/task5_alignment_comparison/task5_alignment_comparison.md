# Task 5: Alignment comparison

## Research objective
Verify alignment-off, ordinary unweighted CORAL, and compatibility-weighted CORAL from existing repository evidence; compare Macro-F1 and source identification; organize seed evidence without accessing closed test partitions or inventing results.

## Experimental methodology
This was a read-only evidence audit of `README.md`, `NOVEL_IDS_MASTER_SPEC.md`, `PROGRESS.md`, Stage 8 source, experiment scripts, configuration, notebooks, and existing saved reports. No training, evaluation, test-data loading, checkpoint changes, preprocessing changes, or existing-output writes were performed. Stage 8 validation values below are from existing progress/decision records. Existing Phase C source-test result text was inspected as an already saved artifact only; the partitions were not reopened.

The main Macro-F1 values for the three-seed comparison are best validation Macro-F1, averaged equally over NSL-KDD and UNSW-NB15 for each seed, then averaged over seeds. The report also preserves dataset-specific three-seed mean and SD where recorded. Seed-level source identification was not measured in the comparison evidence.

## Verified comparison

| Method | Implementation Available | Experiment Completed | Dataset | Evaluation Split | Seeds Available | Macro-F1 | Source Identification | Evidence File | Notes |
|---|---|---|---|---|---|---|---|---|---|
| Alignment-off | Yes | Yes | NSL-KDD and UNSW-NB15 | Source validation; existing closed source-test outputs also saved | 3 (42, 43, 44) | 0.73994750 pooled two-dataset, three-seed validation mean | NOT AVAILABLE | `PROGRESS.md`; `docs/DECISION_RECORD.md`; `docs/EVALUATION_REPORT_SAVED_RESULTS.txt` | lambda=0 validation screen is the alignment-off control. Repository text has only the seed-42 value, not individual seed-43/44 values. |
| Ordinary CORAL (unweighted) | Partial: a `full_alignment` code mode exists; no executed experiment path found | No evidence found | NOT AVAILABLE | NOT AVAILABLE | 0 | NOT AVAILABLE | NOT AVAILABLE | `src/novel_ids/alignment/stage8.py`; `scripts/run_stage7_11_experiment.py` | The training runner instantiates compatibility mode for `full` and `no_alignment` for ablations. No ordinary-CORAL run/config/result was located. |
| Compatibility-weighted CORAL | Yes | Yes | NSL-KDD and UNSW-NB15 | Source validation | 3 (42, 43, 44) | 0.73363581 pooled two-dataset, three-seed validation mean | NOT AVAILABLE | `PROGRESS.md`; `docs/DECISION_RECORD.md`; `docs/APPROVALS_2026-11-26.md` | lambda=0.05. NSL-KDD mean 0.92040215, SD 0.01368113; UNSW-NB15 mean 0.54686947, SD 0.01806564. |

These validation means show alignment-off 0.00631169 higher than compatibility-weighted CORAL in the recorded three-seed aggregate. This is descriptive; no significance test is available. Ordinary CORAL cannot be compared because its experiment is absent.

### Existing closed source-test evidence for alignment-off
The saved Phase C report contains one selected alignment-off result, using the `residual_adaptive_alignment_off` model. These are attack-classification metrics and are reported only as existing closed artifacts:

| Dataset/view | Accuracy | Macro precision | Macro recall | Macro-F1 | Evidence |
|---|---:|---:|---:|---:|---|
| NSL-KDD independent | 0.7910 | 0.8471 | 0.5750 | 0.6219 | `docs/EVALUATION_REPORT_SAVED_RESULTS.txt` |
| NSL-KDD full | 0.7950 | 0.8495 | 0.5797 | 0.6254 | `docs/EVALUATION_REPORT_SAVED_RESULTS.txt` |
| UNSW-NB15 independent | 0.7641 | 0.5159 | 0.4835 | 0.4242 | `docs/EVALUATION_REPORT_SAVED_RESULTS.txt` |
| UNSW-NB15 full | 0.7513 | 0.5168 | 0.4825 | 0.4231 | `docs/EVALUATION_REPORT_SAVED_RESULTS.txt` |

The independent and full views are separate saved evaluations, not extra seeds. No matching ordinary-CORAL or compatibility-weighted Phase C source-test result exists in the inspected report. They are not inferred from validation results.

## Five-seed comparison
No five-seed set was found for any of the three methods. The completed Stage 8 CORAL selection is three seeds (42, 43, 44), not five. The two validation means/SDs above use those three observed runs only. The seed-wise CSV lists exact values where repository text supplies them and marks other individual values NOT AVAILABLE. For the alignment-off control, repository records identify the three-seed aggregate, while only seed 42's exact value is printed in the inspected repository text.

## Compatibility-weighted CORAL investigation
The implementation is in `src/novel_ids/alignment/stage8.py`. It computes scalar compatibility `C`, applies it to weighted covariance, forms normalized CORAL discrepancy, and scales by `lambda_coral`. The approved configuration uses `alpha=0.5` and `lambda_coral=0.05`; references are fitted from source-training representations. Per-dimension compatibility is explicitly disabled with `NotImplementedError` and is not the method used here.

Three-seed validation results are recorded in `PROGRESS.md` and `docs/DECISION_RECORD.md`. The lambda=0.05 arm was selected among evaluated nonzero candidates based on the recorded validation criterion. This establishes an executed compatibility-weighted CORAL experiment. It does not establish a source-test comparison against ordinary CORAL.

## Source identification
“Source identification” is kept separate from attack classification. The project has a dataset-identity probe on shared representation `Z_s`, with validation accuracy 0.997055, balanced accuracy 0.996782, and ROC-AUC 0.999985 (`PROGRESS.md`, Phase A primary freeze). This is one primary-checkpoint diagnostic, not a per-method or per-seed Stage 8 comparison. Therefore source-identification values for all three rows are NOT AVAILABLE. No attack-classification accuracy or Macro-F1 is presented as source-identification performance.

## Evidence and gaps

- Implementation: `src/novel_ids/alignment/stage8.py`.
- Training runner and mode wiring: `scripts/run_stage7_11_experiment.py` (Stage8 construction and saved run config around the training setup).
- Stage 8 three-seed validation selection and aggregate values: `PROGRESS.md` around the Stage8 CORAL Phase B completion; `docs/DECISION_RECORD.md` under Stage8 CORAL screening and Phase B three-seed selection.
- Approved compatibility formula and coefficient: `docs/APPROVALS_2026-11-26.md`.
- Existing closed source-test metrics: `docs/EVALUATION_REPORT_SAVED_RESULTS.txt` alignment-off sections.
- No repository-local result file with exact individual alignment-off seed 43/44 Macro-F1 was located; no five-seed evidence was found.
- No ordinary unweighted CORAL experiment/config/result was found. The Stage8 module contains a `full_alignment` behavior, but the experiment runner does not expose that as an independently trained ordinary-CORAL arm.
- Stage 8 comparison artifacts referenced in progress records under `C:\NOVEL_IDS_runs\...` are outside this repository and were not read under this repository-only audit.

## Final findings
Implementation and completed validation evidence exist for alignment-off and compatibility-weighted CORAL. Ordinary unweighted CORAL has a code-level mode but no verified executed experiment, so it is unavailable for empirical comparison. Three seeds are documented for alignment-off and compatibility-weighted CORAL; no five-seed comparison exists. Source-identification metrics are unavailable per method. Existing Phase C test metrics for alignment-off were read from saved report text only; no closed test partition was accessed. Task 5 is partially complete because the ordinary-CORAL experiment and comparable per-method source-identification results are missing.
