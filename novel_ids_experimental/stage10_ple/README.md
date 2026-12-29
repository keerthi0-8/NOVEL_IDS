# NOVEL-IDS Stage 10 PLE experiment

Status: implementation and engineering preflight complete; full run B seed 43 active; C and winner-seed runs pending.

## Purpose

Compare the existing Stage 10 tokenizer (A, saved baseline) with two PLE variants:

- A — existing Stage 5 token embeddings passed unchanged into the existing Stage 10 Transformer.
- B — replace only the existing Stage 5 numeric projection contribution with a PLE numeric contribution.
- C — add the PLE numeric contribution to the existing Stage 5 token embeddings.

The original Stage 5–6 source files and accepted checkpoints are not modified. All new code is isolated in this directory.

## PLE design

- 16 maximum quantile intervals per feature, fit from source training rows only.
- Quantile boundaries are pooled across the NSL-KDD and UNSW-NB15 training partitions.
- Constant or single-valued features use zero active intervals; features with fewer distinct values use only the available intervals.
- Each interval coordinate is clipped to [0,1]; unused intervals and missing/unavailable numeric values are zero.
- A shared 16-to-128 projection maps the PLE coordinates.
- A feature-identity-conditioned FiLM layer produces scale and shift.
- Stage 5 group embeddings, categorical embeddings, identity vectors, missing/unavailable embeddings, mask projections and availability masks remain intact.
- Stage 10 retains the existing CLS token, Transformer dimensions, attention mask and output interface.

B's numeric term is reconstructed from the frozen Stage 5 numeric_projection using the same identity vectors, preprocessed values and observed-numeric mask as Stage 5. Only that term is subtracted from the existing tokens. No Stage 5 implementation is changed.

## Training contract

- Stage 5 and Stage 6: frozen.
- Stage 7 gate: trainable.
- Stage 8 W_a and W_u projections: trainable; CORAL coefficient 0.05.
- Stage 9: existing parameter-free fusion.
- Stage 10 Transformer and PLE parameters: trainable.
- Stage 11 unified classifier: trainable.
- Existing class-weighted cross-entropy plus the existing Stage 8 alignment/CORAL loss.
- AdamW, learning rate 5e-4, weight decay 1e-4, gradient clip 1.0.
- Batch size 256 per dataset; equal dataset weighting.
- Maximum 20,000 optimizer steps, validation every 500 steps, early stopping after six stale validation checks following at least eight evaluations.
- Train/validation-only inputs; independent test partitions are not opened during implementation or model selection.

## Engineering preflight

- Synthetic CPU tests: 9/9 passed.
- Variant A passthrough matched the original Stage 10 output within 1e-5.
- PLE encoding was checked for bounded outputs, monotonic interval coordinates, constant/few-unique features, missing masks, 78/92 feature shapes and gradients through PLE projection/FiLM.
- One-step actual-data smoke test for B (seed 43): completed; Stage 8 CORAL was active (L_coral 0.7549878; L_align 0.0377494 at lambda 0.05); validation was executed only as an engineering smoke test.
- One-step actual-data smoke test for C (seed 43): completed; Stage 8 CORAL was active (L_coral 0.7549878; L_align 0.0377494 at lambda 0.05); validation was executed only as an engineering smoke test.
- Both smoke tests fitted PLE edges on 241,051 source training rows only; 73/78 feature slots had numeric variation. Edge SHA-256: 8e50716feea8d902bf0e178246ab52b768a0182ada056227cb3520d22c5a22ad.
- The one-step validation metrics are not scientific results and must not be compared with the saved baseline.

## Full experiment schedule

1. B, seed 43.
2. C, seed 43.
3. Winner, seed 42.
4. Winner, seed 44.

A's existing baseline results for seeds 42, 43 and 44 are reused. The B/C one-step smoke checkpoints are not reused for full training.

Acceptance: three-seed mean validation mean macro-F1 must exceed A by at least 1.5 percentage points; neither dataset's validation macro-F1 may fall by more than 2 percentage points; validation accuracy may not decrease on either dataset. Otherwise retain A and stop.

## Execution

Run from the project root with the project venv and PYTHONPATH:

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
& "$PWD\.venv\Scripts\python.exe" ".\novel_ids_experimental\stage10_ple\run_stage10_ple_experiment.py" --ple-variant B --seed 43 --lambda-coral 0.05 --max-steps 20000 --validation-interval 500 --run-dir "C:\NOVEL_IDS_runs\step2_ple_B_seed43"
```

Use `--ple-variant C` and a unique run directory for C. Do not pass `--cache-root`; this experiment needs raw numeric training/validation inputs to construct PLE and the exact Stage 5 numeric contribution.

Outputs belong under `C:\NOVEL_IDS_runs\`, not OneDrive. Keep one heavy process at a time and stop if free RAM <2 GiB, free disk <10 GiB or GPU allocation >=6 GiB.
