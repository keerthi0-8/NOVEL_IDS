# Stage 6 Residual-Collapse Diagnostic (Preliminary)

Date: 2026-11-24 (India time)
Status: Read-only analysis of six completed seed-42 screening candidates. Candidate 7 was still running at the time of this snapshot. This is not a Stage 6 acceptance report.

## Scope and safety

- Source run: `C:\NOVEL_IDS_runs\stage6\approved_screening_20261124_trainvalfix01`
- Read `screening_results.json`, each completed candidate's `best.pt` / `best.json`, and stored loss/validation histories.
- No source code, configs, checkpoints, training process, data artifacts, or active run files were changed.
- No new training, test-set evaluation, unseen-data evaluation, or label-based probe was run.
- Active screening process remained running; candidate 7 was at step 7,000 (best step 7,000) when checked.

## Observed results (six completed candidates)

All six failed the effective-rank collapse gate on both datasets. The required minimum for 64D residuals is 16; observed participation ranks were:

| Candidate | lambda_red | Projection | NSL rank | UNSW rank | NSL residual std min / median / max | UNSW residual std min / median / max |
|---|---:|---|---:|---:|---|---|
| 1 | 0.01 | trainable | 1.234 | 1.760 | 0.1165 / 0.1316 / 0.1605 | 0.1199 / 0.1316 / 0.3249 |
| 2 | 0.1 | trainable | 1.316 | 1.414 | 0.1189 / 0.1261 / 0.1964 | 0.1180 / 0.1491 / 0.2459 |
| 3 | 1.0 | trainable | 1.076 | 1.021 | 0.1090 / 0.1177 / 0.1544 | 0.1532 / 0.1731 / 0.2268 |
| 4 | 0.01 | fixed semi-orthogonal | 1.234 | 1.760 | 0.1165 / 0.1316 / 0.1605 | 0.1199 / 0.1316 / 0.3249 |
| 5 | 0.1 | fixed semi-orthogonal | 1.316 | 1.414 | 0.1189 / 0.1261 / 0.1964 | 0.1180 / 0.1491 / 0.2459 |
| 6 | 1.0 | fixed semi-orthogonal | 1.076 | 1.021 | 0.1090 / 0.1177 / 0.1544 | 0.1532 / 0.1731 / 0.2268 |

Reconstruction skill remained positive: NSL 0.790–0.913 and UNSW 0.809–0.918. Mean absolute active cross-correlation between shared representation and residual was modest in the selected best checkpoints (roughly 0.045–0.095 in the inspected histories). Thus the current evidence does not look like dead residual coordinates or simply strong correlation with the shared representation.

## Preliminary diagnosis

The strongest current explanation is **within-residual dimensional redundancy / highly correlated residual coordinates**, rather than individual dimensions becoming numerically zero.

Evidence:

1. Every reported residual-coordinate standard deviation is above the configured 0.1 floor at the selected checkpoints, and near-zero-dimension count is zero.
2. Despite nontrivial per-coordinate standard deviations, effective rank is only about 1–2 for a 64D residual.
3. `L_mag` enforces marginal scale / a per-coordinate variance floor; it does not directly require residual coordinates to be mutually decorrelated or span independent directions.
4. The approved `L_red` is a cross-covariance penalty between `Z_s` and `R`; it discourages overlap with the shared representation, but it is not a within-`R` decorrelation penalty.
5. `L_info` asks a decoder to reconstruct the 128D error from `R`. A low-rank code can still reconstruct a highly structured error if that error itself is dominated by a small number of directions.

This is a hypothesis supported by the saved metrics, not yet a definitive causal proof. A direct validation-set covariance/eigen-spectrum analysis of the saved residual activations would confirm the correlation structure more directly.

## Additional design observation

For each lambda value, the trainable and fixed semi-orthogonal 64D variants have identical recorded objective, rank, and validation metrics. This is consistent with the current design: the residual `R` is produced before projection, and the projection-geometry objective uses detached `R`, so projection-mode changes do not provide a training signal that changes the residual encoder. Projection mode should therefore not be expected to cure collapse in `R` under this implementation.

## What this means for the next decision

- Do not relax the effective-rank acceptance threshold to make a candidate pass.
- Do not start another full screening or change the approved losses automatically.
- Finish candidates 7–9 and compare whether full-width 128D residuals show the same pattern.
- If all candidates fail, the next proposal should be a narrowly scoped diagnostic/ablation of within-residual covariance control (for example, quantify residual correlation spectrum first). Any new loss term or architecture/training change requires explicit approval before implementation or training.
- Keep the current Stage 6 probe and Stage 7 gates closed until a candidate meets the approved acceptance criteria and the user explicitly authorizes the next milestone.

## Snapshot caveat

Candidate 7 was still active at step 7,000 when this report was written; candidates 8 and 9 had not yet been reported complete. All conclusions are preliminary and limited to the six completed 64D candidates.
