# Evidence and gaps

## Inspected

- `README.md`, `NOVEL_IDS_MASTER_SPEC.md`, and `PROGRESS.md`.
- `src/novel_ids/alignment/stage8.py` and relevant Stage 7–11 training/evaluation scripts.
- Stage 6/Stage 8 configuration files and the repository notebook inventory.
- Saved metric/result files, including `docs/EVALUATION_REPORT_SAVED_METRICS.json` and `docs/EVALUATION_REPORT_SAVED_RESULTS.txt`.
- Existing run notes and decision records in `docs/DECISION_RECORD.md` and `docs/APPROVALS_2026-11-26.md`.

## Verified evidence

- `stage8.py` implements scalar compatibility estimation and normalized compatibility-weighted CORAL. It also has `no_alignment` and `full_alignment` modes. Per-dimension compatibility is deliberately not implemented.
- `run_stage7_11_experiment.py` wires `full` to compatibility mode and all listed non-full ablations to `no_alignment`; it does not expose a separately trained ordinary unweighted CORAL arm.
- `PROGRESS.md` records the three-seed validation means for lambda=0 and lambda=0.05 and dataset-wise mean/SD for the latter. `docs/DECISION_RECORD.md` contains exact seed values for compatibility-weighted lambda=0.05 (seeds 42, 43, 44) and seed 42 for lambda=0.
- `docs/EVALUATION_REPORT_SAVED_RESULTS.txt` stores alignment-off Phase C attack-classification results for independent and full views of both datasets. These are saved, closed results; no partitions were reopened.
- A `Z_s` dataset-identity probe is recorded at 0.997055 validation accuracy, 0.996782 balanced accuracy, and 0.999985 ROC-AUC. It is not a comparison across Stage 8 methods.

## Missing evidence and limitations

- No ordinary unweighted CORAL training run or saved result was found. Its code mode alone does not establish experimental completion.
- No five-seed runs were found. Available Stage 8 selection evidence is three seeds (42, 43, 44).
- Exact alignment-off seed 43/44 Macro-F1 values are not printed in the repository-local text files inspected; only seed 42 and the three-seed aggregate are available here.
- No per-method source-identification probe results exist. Attack-classification metrics must not be interpreted as source identification.
- The selected alignment-off source-test result is single-seed evidence and is not directly paired with weighted-CORAL test metrics. Comparable saved test results for the latter were not found.
- Run artifacts cited at `C:\NOVEL_IDS_runs\...` are outside the repository and were not accessed.

## Safety validation

This audit did not run training/evaluation code, access test partitions, modify model code/configuration/preprocessing/checkpoints, or write to existing results. Only the four deliverables in `reports/task5_alignment_comparison/` were created. Git status should show these new files only for this task.
