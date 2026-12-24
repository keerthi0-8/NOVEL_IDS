# NOVEL-IDS Stage 6 screening — interim report

**Capture:** 2026-11-24 live status check  
**Active run:** `C:\NOVEL_IDS_runs\stage6\approved_screening_20261124_trainvalfix01`  
**Scope:** approved nine-candidate seed-42 screening only. This is an interim report, not a final Stage 6 decision.

## Status at capture

- Completed candidate result records: 5 / 9.
- Candidate 6 best checkpoint: step 5000 (best step 5000), objective 0.0021846277396065724.0021846277396065724.
- Screening process: Screening process active.
- Candidates 7–9 remain pending until the runner reaches them.

## Completed candidates

| Candidate | Final step | Best step | Best validation objective | NSL effective rank | UNSW effective rank | Eligible |
|---|---:|---:|---:|---:|---:|---|
| d64_trainable_lred0.01 | 10000 | 10000 | 0.00121968 | 1.234 | 1.760 | False |
| d64_trainable_lred0.1 | 10000 | 9500 | 0.00124864 | 1.316 | 1.414 | False |
| d64_trainable_lred1 | 10000 | 9500 | 0.00134822 | 1.076 | 1.021 | False |
| d64_fixed_semi_orthogonal_lred0.01 | 10000 | 10000 | 0.00121968 | 1.234 | 1.760 | False |
| d64_fixed_semi_orthogonal_lred0.1 | 10000 | 9500 | 0.00124864 | 1.316 | 1.414 | False |

All five completed candidates were rejected by the approved collapse gate on both source datasets. Positive reconstruction skill does not override the independent effective-rank gate. The rejection is not evidence that the residual has no detection utility; the paired validation probes have not yet been run for these rejected candidates under the current screening selection protocol.

## Interpretation and limits

- The approved minimum effective rank is 25% of residual width: 16 for width 64 and 32 for width 128.
- The five completed candidates have very low participation effective ranks relative to the required thresholds.
- Candidate 6 is still a partial training checkpoint at capture; do not classify it as accepted/rejected until its final validation record and gate outcome exist.
- No fallback hyperparameters, altered thresholds, or architecture changes are authorized by this report.
- Do not select finalists until all nine candidates finish and pass both-dataset gates.
- No test/unseen evaluation, Stage 7 training, or joint fine-tuning is authorized.

## Approved next action

Allow the existing sequential screening runner to finish candidates 6–9. Afterward, apply the existing gates and select up to two eligible candidates exactly as specified. If fewer than two candidates pass, report the actual eligible count; do not invent replacements.

