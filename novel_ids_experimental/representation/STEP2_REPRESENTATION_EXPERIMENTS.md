# NOVEL-IDS Step 2 — Stage 5B representation experiments

**Status (2026-12-13): CANCELLED.** The 20-run adapter grid was started, then stopped at the project owner's request. Seed 42 completed; seed 43 was interrupted with its best checkpoint at step 7,000. All artifacts are retained. Do not resume this grid.

## Safety and isolation

- All new code is under novel_ids_experimental/representation/.
- No accepted source file under src/novel_ids/ was edited.
- No accepted checkpoint, dataset, split, prediction, or manifest was modified.
- The experiment trainer reads only data/interim/stage6_trainval_only/*_inputs.joblib and the separate *_labels.joblib files.
- It validates the train/validation-only manifest policy and SHA-256 hashes before loading either artifact.
- The strict Stage 6 artifact readers reject any test partition or unexpected fields.
- No independent test data is used for fitting, model selection, or tuning.

## Four matched configurations

All configurations share the same audited Stage 5A tokenization, feature identities, shared encoder, per-dataset classification heads, reconstruction decoder, losses, optimizer settings, batch sizes, validation protocol, and seed schedule.

1. **shared_only** — remove the 5B adapter from the active gradient path and set Z_d = Z_s.
2. **shared_context** — retain the current shared-context adapter as the existing-implementation reference.
3. **dataset_specific** — use separate, context-conditioned NSL-KDD and UNSW-NB15 adapters to produce Z_d; freeze the unused shared-context adapter.
4. **combined** — retain the shared-context adapter and add a separately parameterized per-dataset residual adapter with a learned scalar residual scale.

The classification head continues to use Z_s, while the reconstruction decoder uses Z_d, matching the existing Stage 5 objective contract. Consequently, adapter effects on classification are mediated through shared encoder gradients, not a direct classifier input change.

## Paired experiment schedule

- Configurations: 4
- Seeds: 42, 43, 44, 45, 46
- Total planned runs: 20
- Default maximum: 10,000 optimizer steps per run
- Validation interval: 500 steps
- Identical active v2 train/validation partitions and training-only class weights
- Output root: C:\NOVEL_IDS_runs\step2_representation\

Each completed run saves its checkpoint and detailed validation-only metrics: Accuracy, Macro Precision, Macro Recall, Macro-F1, Weighted-F1, and per-class Precision/Recall/F1/support. The aggregate report records per-seed values, means, and sample standard deviations. No automatic architecture winner is declared solely from one seed.

## Resource protection

- Stop before training if free RAM is below 2 GiB.
- Recheck resources after train/validation arrays and model are loaded.
- Recheck every 25 optimizer steps; stop if free RAM drops below 2 GiB, free disk below 10 GiB, or CUDA allocation reaches 6 GiB.
- One training process at a time; clean up the trainer and CUDA cache between runs.
- The current observed preflight environment had approximately 2.8–3.0 GiB free RAM, 16.1 GiB free C: disk, and 5.8 GiB free GPU memory. This is close to the RAM floor; full runs must pass the live resource checks.

## Files

- dataset_adapter_v2.py — per-dataset adapter blocks and adapter bank.
- dual_encoder_v2.py — wrapper that selects one of the four adapter modes.
- stage5_training_v2.py — train/validation-only loader, experiment trainer, resource guard, detailed validation metrics.
- preflight_adapters_v2.py — small synthetic CPU forward/backward smoke test; does not load real data or train.
- run_stage5_experiments.py — 4 x 5-seed runner; prints plan only by default, training requires --run.

## Current execution boundary

The new Python modules passed an initial compileall syntax check before the final resource-guard and detailed-metric edits. The first synthetic smoke-test attempt exposed a test assertion that incorrectly expected both dataset adapters to receive gradients from a single-dataset batch; the test was corrected to exercise each dataset branch separately. A subsequent smoke-test launch was held by the ChatGPT/Desktop Commander safety confirmation UI. No run was started by that held call.

Next action after the user presses Run on the pending synthetic preflight action: execute the smoke test, fix any genuine code failures, then perform a train/validation-only data-loader preflight under the resource gate. Do not launch the 20-run schedule until the adapter and data-loader preflights pass.


## 2026-12-13 owner decision — adapter grid cancelled; revised Step 2 scope

The four-configuration, five-seed adapter grid is CANCELLED and must not be resumed. The owner decision is based on: (1) the per-dataset branches in configurations 3 and 4 do not meet the approved unseen-dataset zero-shot design; (2) the owner reports a small dataset-specific branch probe contribution (approximately +0.017 mean macro-F1; retained here as an owner-supplied rationale pending independent reproduction); and (3) 20 runs are unnecessary for the decision. The existing Shared-Context Adapter remains the approved Stage 5 design. All experimental files and run outputs remain as historical evidence; no files were deleted and no original Stage 5 implementation or checkpoint was changed. Stop evidence: `C:\NOVEL_IDS_runs\step2_adapter_grid\STOPPED_STATUS.md`.

The revised Step 2 scope is one Stage 10 tokenizer improvement using piecewise-linear numeric embeddings (PLE). Stage 5 protected files, Stage 5 snapshot, and Stage 6 checkpoint remain untouched. Compare baseline tokenizer A against PLE-only B and additive PLE C using validation data only, with at most four new runs and the stated acceptance gate. Independent test evaluation is permitted only after acceptance under the explicit post-hoc disclosure and one-shot protocol in the owner message dated 2026-12-13. Implementation/training is not started until the Stage 5–9 freeze semantics and CORAL training objective are reconciled; see the current implementation review.

## 2026-12-13 follow-up — Stage 10 PLE implementation supersedes the cancelled adapter grid

The adapter grid remains cancelled and must not be resumed. The owner selected Option 2 for the revised Stage 10 tokenizer experiment: Stage 5–6 frozen; Stage 7 gate and Stage 8 W_a/W_u trainable; Stage 8 CORAL lambda 0.05 active; Stage 9 parameter-free; Stage 10 Transformer/PLE and Stage 11 classifier trainable. The isolated implementation and full experiment runner now live in `novel_ids_experimental/stage10_ple/`. See its README and the latest `PROGRESS.md` entry for the design, tests and preflight evidence. No full comparative training has started.


## 2026-12-13 owner follow-up — first full Stage 10 PLE run launched

The implementation/preflight gate passed (9/9 synthetic tests; actual-data one-step smoke tests for B and C). The owner selected Option 2: Stage 5–6 frozen, Stage 7 gate and Stage 8 W_a/W_u trainable, CORAL lambda 0.05 active, Stage 9 parameter-free, Stage 10/11 trainable. Full B / seed 43 training is now active under `C:\NOVEL_IDS_runs\step2_ple_B_seed43_full`; 20,000-step maximum, validation every 500. The one-step smoke runs and 20-step speed preflight are engineering checks only, not candidate-selection results. No independent test partition has been accessed.
