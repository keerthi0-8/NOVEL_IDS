# Experiment configurations and feasibility

## Existing Stage 8 implementations

- **Alignment-off:** `Stage8SelectiveAlignment(mode="no_alignment", coral_lambda=0.0)` returns zero CORAL and zero alignment loss. Existing Stage7–11 ablation runner also suppresses Stage8 projected outputs in the `residual_adaptive` / `alignment_off` path.
- **Ordinary unweighted CORAL:** `Stage8SelectiveAlignment(mode="full_alignment", coral_lambda=lambda)` replaces each sample compatibility weight with one. `weighted_covariance` with constant unit weights is the ordinary centered population covariance, and normalized covariance discrepancy is the ordinary normalized CORAL objective. This is a valid ordinary CORAL implementation in the module.
- **Compatibility-weighted CORAL:** `mode="compatibility"`, compatibility scalar C estimated from training-fitted source references and feature metadata, weighted covariance, and normalized CORAL. The existing approved coefficient is lambda_coral=0.05, alpha=0.5.

## Existing runner protocol

`scripts/run_stage7_11_experiment.py` uses the frozen Stage5 snapshot and frozen Stage6 branch, trains Stage7/Stage8 projections/Stage10/Stage11, uses the two source datasets' training partitions, and selects the best checkpoint by mean validation Macro-F1. It fixes seed, 20,000-step maximum, validation interval 500, early stopping after six non-improving validations once at least eight evaluations are available, 256 examples per dataset per training batch, AdamW learning rate 5e-4, weight decay 1e-4, and validation-only scoring. The current runner maps `ablation=full` to compatibility mode and other listed ablations to no_alignment; it has no CLI option for `full_alignment`.

## Why no new experiment was launched

The runner hard-codes frozen inputs at `C:\NOVEL_IDS_runs\stage6\stage5_input_snapshot\best.pt` and `C:\NOVEL_IDS_runs\stage6\accepted_candidate09_lambda1_seed42\best.pt`. Both files were absent in the current environment. Repository-local `data/` inputs are also absent. The existing selection JSON and sequence log at `C:\NOVEL_IDS_runs\stage7_11\...` were absent as well. Without the frozen checkpoints, train/validation features and labels, and exact preprocessing artifacts, new seed runs cannot follow the approved pipeline or verify data/checkpoint provenance.

A runner change or ordinary-CORAL run was not attempted. It would be unsafe to create results without the frozen inputs. No code/configuration/checkpoint or existing output was changed. This leaves ordinary CORAL implemented but experimentally unevaluated here.
