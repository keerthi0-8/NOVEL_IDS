# Evidence, limitations, and safety record

## Evidence inspected

Repository documentation and experiment evidence: `README.md`, `NOVEL_IDS_MASTER_SPEC.md`, `PROGRESS.md`, `docs/DECISION_RECORD.md`, `docs/APPROVALS_2026-11-26.md`, `docs/EVALUATION_REPORT_SAVED_METRICS.json`, and `docs/EVALUATION_REPORT_SAVED_RESULTS.txt`.

Implementation: `src/novel_ids/alignment/stage8.py`, `scripts/run_stage7_11_experiment.py`, `scripts/phaseA_calibrate_primary.py`, and available Stage8/Stage11 test source. Configurations and notebooks were inventoried. Existing test report text was only read as a saved artifact; no test partition was opened.

## Existing validation evidence

`PROGRESS.md` records three-seed aggregate results for lambda=0 and lambda=0.05:

- Alignment-off / lambda=0: pooled two-dataset Macro-F1 mean 0.73994750. NSL-KDD mean 0.93311261, SD 0.02082176; UNSW-NB15 mean 0.54678238, SD 0.01299701.
- Compatibility-weighted CORAL / lambda=0.05: pooled two-dataset Macro-F1 mean 0.73363581. NSL-KDD mean 0.92040215, SD 0.01368113; UNSW-NB15 mean 0.54686947, SD 0.01806564.

`docs/DECISION_RECORD.md` records weighted-CORAL seed results: seed 42 = 0.72995713, seed 43 = 0.7381580062, seed 44 = 0.7327922916. For alignment-off the inspected repository text gives seed 42 = 0.73723568 and the three-seed aggregate, but not exact seed 43 and 44 scores.

The difference in recorded pooled means is 0.00631169 in favor of alignment-off. This is descriptive only. No uncertainty estimate for this pooled two-dataset score is claimed because per-seed combined scores were unavailable. The dataset-specific means and SDs are reported directly from the existing record.

## Five-seed status

Target seeds are 42–46. Existing evidence supports three seeds for alignment-off and compatibility-weighted CORAL. No valid evidence for seeds 45/46 was found. Exact alignment-off seed 43/44 scores are not available in repository-local text. Ordinary CORAL has zero verified runs. Therefore no method has a valid five-seed comparison.

## Source identification

The existing probe predicts dataset identity from shared representation `Z_s`, using source labels and source-validation representations. Existing primary-checkpoint validation metrics are accuracy 0.997055, balanced accuracy 0.996782, and ROC-AUC 0.999985. `Z_s` is produced by frozen Stage5 upstream of Stage8. This one result is a shared-representation diagnostic, not a repeated per-method or per-seed evaluation. The source comparison CSV keeps per-method values NOT AVAILABLE rather than replicating it.

## Test-only saved evidence

`docs/EVALUATION_REPORT_SAVED_RESULTS.txt` includes saved alignment-off attack-classification metrics for NSL-KDD and UNSW-NB15 independent/full views. Those results are documented in the earlier report and are not used to compare methods here. No test partition was reopened, and no test evaluation was run.

## Execution blocker and preservation

No new experiments could be run because repository-local `data/` is absent and the fixed Stage5/Stage6 frozen checkpoints expected by the runner are absent at their recorded `C:\NOVEL_IDS_runs\...` locations. The prior Stage8 selection JSON/sequence log at those locations are also absent. Reconstructing or refitting preprocessing, substituting checkpoints, or silently sourcing data elsewhere would violate the specified frozen protocol.

No training/evaluation process was launched. No existing code, configuration, checkpoint, preprocessing artifact, or result was edited. The six files in this directory are new deliverables. No commit or push was made.
