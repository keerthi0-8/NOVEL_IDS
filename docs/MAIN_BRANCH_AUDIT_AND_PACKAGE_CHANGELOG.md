# Remote main audit and Task 1–5 package additions

Audit date: 2027-01-02

## Remote baseline inspected

- Remote: `origin` → `https://github.com/keerthi0-8/NOVEL_IDS.git`
- Remote branch: `main`
- Remote commit inspected: `a6a0620e774ee9be6db28a8b2c05c06fe4216467`
- Commit subject: `Add Task 6 and Task 7 experiments and notebooks`
- The repository already contained the NOVEL-IDS source tree, config, tests, inference API, Stage 5/6 training and cache builders, Stage 7–11 runner, Task 6/7 experiment scripts, notebooks, and curated experiment evidence.

## Existing files reused (not duplicated)

- `scripts/run_task7_heldout_ood.py` — original-encoder leave-one-family-out runner.
- `scripts/build_stage6_trainval_artifacts.py`, `build_stage6_embedding_cache.py`, `build_stage7_11_input_cache.py` — existing data/cache preparation infrastructure.
- `src/novel_ids/representation/stage5_training.py` and `src/novel_ids/residual/stage6_training.py` — original Stage 5/6 trainers.
- Existing Stage 7–11 modules and OOD scoring implementations.
- Existing task1–task9 evidence under `docs/experiment_evidence/`.

## Added files

- Task 1 saved result extraction and 35-run summary JSON/CSV.
- Task 2 generated Z_u/Z_t runner and its reproducible builder.
- Task 3 isolated-worktree artifact filter, fresh Stage 5/6 trainer, and configurable Stage 5 cache builder.
- Task 3 final Stage 7–11 seed wrapper.
- Task 4 exact-settings exporter and 21-run matrix launcher.
- Task 5 HGB confidence-rejection gate evaluator.
- Task 3/4/5 YAML experiment configurations and this reproduction guide.

## Size and artifact policy

The new package adds scripts, YAML/Markdown, and compact result JSON/CSV only. It does not add raw datasets, model checkpoints, probability arrays, feature caches, or the full local runs tree. The existing `.gitignore` already excludes `data/`, virtual environments, checkpoints, joblib/pickle artifacts, logs, and temporary files; it has been extended for generated experiment/cache directories.

The inspected remote tree had only one tracked file larger than 1 MiB: `notebooks/Task6.ipynb` (about 1.21 MiB). Existing small model/demo binaries were not removed because they predate this package and were not modified; their runtime role should be verified before any cleanup. No existing evidence or model assets were deleted.

## Safety and branch isolation

The package was prepared in a separate worktree based directly on the fetched remote `main` commit. The active local `Vaishnavi` branch, its uncommitted files, and its local progress/decision records were not merged, overwritten, or discarded during this package preparation. Protected Stage 5/6 source files were not modified.


## Additional portability assets

- Preserved the frozen default `config/datasets.yaml` byte-for-byte because it is part of checkpoint provenance. Added portable `datasets.bootstrap.yaml` and `datasets.v2.yaml` templates, plus a frozen restore copy, so contributors can prepare data with relative paths and restore the verified config before Stage 5/6 and Task 7.
- Added seven small feature metadata/preprocessor assets with a SHA-256 manifest and a safe restore script (about 1.5 MB total).
- Added the exact original Stage 5 and Stage 6 checkpoint weights (about 22 MB total), because the original-encoder Task 4 runs cannot be reproduced without these weights. Their hashes are verified by the Task 7 runner. No raw or processed row-level dataset files were added.
