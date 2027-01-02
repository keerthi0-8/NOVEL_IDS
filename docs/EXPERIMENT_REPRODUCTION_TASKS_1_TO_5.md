# Reproducible experiment package: Tasks 1–5

This package extends the Task 6/7 implementation already present in `main`. It reuses the original Stage 5/6/7–11 implementation where specified and creates separate scripts for modified protocols. It does not bundle raw datasets, checkpoints, caches, virtual environments, or the full `C:\NOVEL_IDS_runs` directory.

## Added repository assets

| Task | Assets |
|---|---|
| 1 | `scripts/experiment_evidence/export_task1_saved_evidence.py`; saved extraction in `docs/experiment_evidence/task1/` |
| 2 | `scripts/experiment_evidence/build_task2_zut_runner.py`; generated copy `scripts/run_task7_heldout_ood_zut.py` |
| 3 | `scripts/experiment_evidence/prepare_task3_filtered_artifacts.py`; `train_task3_fresh_encoders.py`; configurable Stage 5 cache builder |
| 4 | `export_task7_run_settings.py`; `run_task4_family_matrix.py`; family/seed protocol YAML |
| 5 | `evaluate_task5_rejection_gate.py`; rejection-gate protocol YAML |

## Task 1 — export saved results only

The saved Phase C result is read-only evidence. Do not rerun or reopen the closed source-test partitions.

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD\scripts"
python scripts\experiment_evidence\export_task1_saved_evidence.py `
  --results-json C:\NOVEL_IDS_runs\phaseC_recovery_20261126\results.json `
  --stage7-runs-root C:\NOVEL_IDS_runs\CIC_IDS2017_download\validation\task3_task4_comparisons\task4_stage7_grid_v2_recovery2 `
  --stage7-runs-root C:\NOVEL_IDS_runs\CIC_IDS2017_download\validation\task3_task4_comparisons\task4_stage7_grid_v2_recovery6 `
  --output docs\experiment_evidence\task1\task1_saved_results_and_stage7_run_inventory.json
```

The extraction identifies both NSL-KDD independent and full result fields and inventories 35 Stage 7 result JSONs. Each entry includes source path, SHA-256, seed, steps, best validation Macro-F1 and compact per-dataset validation metrics.

## Task 2 — compare Z_u and Z_t distances

Generate the separate runner from the existing Task 7 script. The builder refuses to patch if the source function has materially changed.

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD\scripts"
python scripts\experiment_evidence\build_task2_zut_runner.py
```

The generated `run_task7_heldout_ood_zut.py` collects both `Z_u` (Stage 9 output) and `Z_t` (Stage 10 output). It independently fits class-conditional Mahalanobis models and combined Mahalanobis/energy scores. Each embedding score's threshold is calibrated from known source-validation records only (95th percentile). AUROC, AUPR and FPR95 are calculated against the held-out family on the selected validation partition. No independent test partition is loaded.

Example with original encoders (default checkpoint references):

```powershell
python scripts\run_task7_heldout_ood_zut.py --seed 42 --run-dir C:\NOVEL_IDS_runs\task2_zut\backdoor_seed42 `
  --heldout-dataset unsw_nb15 --heldout-class UNSW_Backdoor --device cuda
```

For Task 3, add `--stage5-checkpoint`, `--stage6-checkpoint`, `--stage5-sha256` and `--stage6-sha256`. If using a cache, it must be freshly generated for that exact Stage 5 checkpoint and its manifest hash must match.

## Task 3 — train a Backdoor-excluded encoder in an isolated worktree

Do not edit the original project data or protected Stage 5/6 source files. Create a separate worktree from the same `main` commit. The preparation script copies necessary feature metadata, creates filtered unified artifacts, and filters Stage 6 train/validation input and label artifacts in the isolated worktree. It preserves the frozen config/datasets.yaml byte-for-byte; the Stage 5 trainer uses a runtime-only artifact-path override for the filtered unified artifacts.

```powershell
git worktree add --detach C:\NOVEL_IDS_Task3_Backdoor origin/main
$env:PYTHONPATH = "$PWD\src;$PWD\scripts"
python scripts\experiment_evidence\prepare_task3_filtered_artifacts.py `
  --source-root C:\NOVEL_IDS_Project --isolated-root C:\NOVEL_IDS_Task3_Backdoor `
  --dataset unsw_nb15 --heldout-class UNSW_Backdoor `
  --output-manifest C:\NOVEL_IDS_runs\task3_backdoor\filtered_artifacts_manifest.json
```

Run fresh Stage 5 then Stage 6 training inside the isolated worktree. The Stage 5 trainer selects the filtered unified artifacts without changing the checkpoint-protected config:

```powershell
Set-Location C:\NOVEL_IDS_Task3_Backdoor
$env:PYTHONPATH = "$PWD\src;$PWD\scripts"
python scripts\experiment_evidence\train_task3_fresh_encoders.py `
  --seed 42 --device cuda `
  --stage5-run-dir C:\NOVEL_IDS_runs\task3_backdoor\stage5_seed42 `
  --stage6-run-dir C:\NOVEL_IDS_runs\task3_backdoor\stage6_seed42
```

The training script records both checkpoint hashes. After Stage 5/6 training finishes, switch back to the main project worktree, which must retain the original full Stage 6 train/validation input and label artifacts. Run the final Stage 7–11 evaluation there with seeds 42, 43 and 44, the new checkpoint paths/hashes, and the Z_u/Z_t runner. The runner excludes the held-out family from Stage 7 training and uses its restored validation rows only for final development evaluation. The independent source-test partitions remain closed.

### Rebuild Stage 5-derived cache

The original cache builder has fixed checkpoint constants. The separate `build_stage7_11_input_cache_for_checkpoint.py` accepts explicit checkpoint, expected hash, input root and output root. It retains CUDA and resource gates.

```powershell
python scripts\build_stage7_11_input_cache_for_checkpoint.py `
  --stage5-checkpoint C:\NOVEL_IDS_runs\task3_backdoor\stage5_seed42\best.pt `
  --expected-stage5-sha256 <STAGE5_SHA256> `
  --input-root C:\NOVEL_IDS_Project\data\interim\stage6_trainval_only `
  --output-root C:\NOVEL_IDS_runs\task3_backdoor\cache_stage5_seed42
```

Never use an old encoder cache. The manifest records the Stage 5 SHA-256 and the Task 7 runner checks it. The Stage 6 residual branch is loaded from the separately supplied Stage 6 checkpoint.

## Task 4 — 21 original-encoder family runs

Task 4 uses the original Stage 5/6 checkpoints and original `run_task7_heldout_ood.py`, not the Task 3 encoder. Export the exact non-seed settings from the first Backdoor run's `run_config.json`:

```powershell
python scripts\experiment_evidence\export_task7_run_settings.py `
  --run-dir C:\NOVEL_IDS_runs\task3_backdoor\stage7_11\backdoor_seed42 `
  --output experiment_configs\task4_first_backdoor_settings.json
```

For Task 4, omit `--cache-root` unless you have a separate cache built with the original Stage 5 encoder. Never pass the new Task 3 encoder cache to Task 4. If using an original-encoder cache, pass that original cache path explicitly. Then dry-run the matrix:

```powershell
python scripts\experiment_evidence\run_task4_family_matrix.py `
  --settings-json experiment_configs\task4_first_backdoor_settings.json `
  --run-root C:\NOVEL_IDS_runs\task4_family_matrix --dry-run
```

Remove `--dry-run` to execute. The matrix is seven families x three seeds (21 runs): six UNSW families and NSL_R2L on NSL-KDD. Worms and U2R are intentionally excluded. It stops on the first failed run and never overwrites an existing run directory.

## Task 5 — HGB rejection gate

The evaluator expects prepared, feature-aligned CSVs with the same numeric feature columns and one label column. It trains HGB after excluding the selected family, calibrates the threshold on known validation rows only, and evaluates rejection rates on each supplied dataset.

```powershell
python scripts\experiment_evidence\evaluate_task5_rejection_gate.py `
  --train-csv train.csv --known-validation-csv known_validation.csv `
  --label-column label --family UNSW_Backdoor --seed 42 `
  --evaluation-csv UNSW_NB15=unsw_eval.csv `
  --evaluation-csv NSL_KDD=nsl_eval.csv `
  --evaluation-csv IoT23=iot23_eval.csv `
  --evaluation-csv CIC_IDS2017=cic_eval.csv `
  --output C:\NOVEL_IDS_runs\task5_backdoor\result.json
```

The threshold is the 95th percentile of `1 - max(class_probability)` on known validation only. The output JSON and companion log include threshold, AUROC/AUPR/FPR95 where both known and held-out labels exist, rejection rates and Normal/Known_attack/Uncertain/Unfamiliar counts by benign, known-attack and removed-family groups.

## Data, checkpoints and ZIP-size policy

Commit source code, YAML/JSON experiment configurations, compact result summaries, hashes and documentation. Do not commit raw datasets, `data/`, `.venv/`, cache arrays, full `NOVEL_IDS_runs`, temporary predictions or large training checkpoints. Store large checkpoints as versioned release assets or an approved artifact store; publish SHA-256 and retrieval instructions in manifests. Contributors can rebuild caches using the scripts and their own authorized dataset copies.

## Validation caveats

- Task 3 is a distinct leave-one-family-out encoder protocol, not an independent-test result.
- Task 4 uses original encoders and reuses the first Backdoor run's non-seed settings exactly.
- Task 5 evaluation data must be transformed into the same documented feature schema as HGB training data. The script fails on schema mismatch rather than inventing missing values.
- Official source-test partitions remain closed. Threshold selection and model selection use known validation data only.


### Run Task 3 final seeds 42, 43 and 44

After encoder training in the isolated worktree, return to the main project worktree (with the original full Stage 6 train/validation input artifacts). Run seed 42 with the new encoder checkpoints; this is the final held-out validation run, not a training-data preparation step:

~~~powershell
python scripts\run_task7_heldout_ood_zut.py --seed 42 `
  --run-dir C:\NOVEL_IDS_runs\task3_backdoor\stage7_11\backdoor_seed42 `
  --heldout-dataset unsw_nb15 --heldout-class UNSW_Backdoor --device cuda `
  --stage5-checkpoint C:\NOVEL_IDS_runs\task3_backdoor\stage5_seed42\best.pt `
  --stage6-checkpoint C:\NOVEL_IDS_runs\task3_backdoor\stage6_seed42\best.pt `
  --stage5-sha256 <STAGE5_SHA256> --stage6-sha256 <STAGE6_SHA256>
~~~

That run writes the exact run_config.json. Export those settings, then run the remaining seeds:

```powershell
python scripts\experiment_evidence\export_task7_run_settings.py `
  --run-dir C:\NOVEL_IDS_runs\task3_backdoor\stage7_11\backdoor_seed42 `
  --output C:\NOVEL_IDS_runs\task3_backdoor\task3_stage7_settings.json

python scripts\experiment_evidence\run_task3_final_stage7_seeds.py `
  --settings-json C:\NOVEL_IDS_runs\task3_backdoor\task3_stage7_settings.json `
  --stage5-checkpoint C:\NOVEL_IDS_runs\task3_backdoor\stage5_seed42\best.pt `
  --stage6-checkpoint C:\NOVEL_IDS_runs\task3_backdoor\stage6_seed42\best.pt `
  --stage5-sha256 <STAGE5_SHA256> --stage6-sha256 <STAGE6_SHA256> `
  --heldout-dataset unsw_nb15 --heldout-class UNSW_Backdoor `
  --run-root C:\NOVEL_IDS_runs\task3_backdoor\stage7_11\final_seeds --seeds 43 44
```

The wrapper verifies both checkpoint hashes, reuses the seed-42 non-seed settings, records an encoder-version manifest, and refuses to overwrite prior run directories.


For a G2-faithful run, the CSV feature columns must contain the same frozen `Z_t + dataset-preprocessed numeric features` used by the G2 model, with identical names/order across training, validation and evaluation CSVs. If the CSV contains only raw numeric features, label the experiment as a separate numeric-only HGB baseline rather than claiming it reproduces G2. The HGB hyperparameters and square-root inverse-frequency sample weighting in this evaluator follow the repository's G2 HGB training family.


## Checkpoint and metadata bootstrap

The original Task 7 runner now defaults to the versioned checkpoints under `assets/checkpoints/original_encoders/`. The checkpoint manifest records their exact SHA-256 values. For a fresh clone, first follow `docs/DATASET_SETUP_GUIDE.md` and run `python scripts/experiment_evidence/restore_feature_metadata.py --check-only` to verify the small feature metadata files. The new encoder cache builder accepts explicit checkpoint paths and hashes; never reuse a cache generated from a different encoder.
