# NOVEL-IDS — Resume / Hard-stop record
Date: 2026-12-23
Status: HARD STOP — do not resume the current one-go workflow without a revised test-integrity protocol.

## Reason for hard stop
During preparatory inspection, the following pre-existing independent-test artifacts were read before the authorized Phase 9 step:
- C:\NOVEL_IDS_runs\phaseC_recovery_20261126\results.json
- C:\NOVEL_IDS_runs\phaseC_recovery_20261126\predictions\nsl_kdd_test_independent_primary.csv
- C:\NOVEL_IDS_runs\phaseC_recovery_20261126\predictions\unsw_nb15_test_independent_primary.csv

These files contain saved independent-test results/predictions. This violated the instruction not to open test data outside Step 4/Phase 9. No new test evaluation, tuning, or metric computation was run in this turn, but the existing test artifacts were exposed. The original protocol's test-integrity condition is therefore no longer clean for this run. Do not use those opened files to select, tune, calibrate, or claim fresh Phase 9 results.

## Processes stopped
The Phase 3 HGB Python process(es) and the Phase 3 orchestrator were force-stopped after the hard stop. No selector was launched. Verify the process list before any future continuation.

## Last verified Phase 3 state
- HGB models complete: 9 of 16.
- Completed models: NSL-KDD G1 seeds 42–45; NSL-KDD G2 seeds 42–45; UNSW-NB15 G1 seed 42.
- The next model, UNSW-NB15 G1 seed 43, had entered training when the progress file was last read.
- Latest HGB log recorded HGB_COMPLETE unsw_nb15/G1/seed42 at 2026-12-23 14:06:41.
- Phase 3 progress JSON still showed overall RUNNING; no ensemble report or selection manifest had been produced.
- Phase 3 run folder remains: C:\NOVEL_IDS_runs\improve_20261223\phase3\
- No partial run outputs were deleted.

## Experimental-code changes made before the hard stop
- novel_ids_experimental\improve\phase3_ensemble_select.py: schema-agnostic selection restricted to G1/E1; G2/E2 remain source-format diagnostic ceilings. Candidate confidence and OOD thresholds are clamped so they cannot be lower than primary thresholds. Python AST syntax check passed.
- novel_ids_experimental\improve\continue_phase3.ps1: on-disk resume loop restricted to one HGB resume. The already-running orchestrator had loaded its earlier script version; it was manually stopped at the hard stop.
- docs\DECISION_RECORD.md and PROGRESS.md were appended with status/decisions.

## Integrity statement
No protected Stage 5 source files, protected checkpoints, raw datasets, train/validation splits, or production inference files were modified. No package was installed, no Git operation was performed, and no files were deleted. The HGB process was stopped before completion.

## Safe next step
Do not continue Phase 9 against the same already-opened test artifacts under the original one-time untouched evaluation claim. Establish a new, genuinely untouched holdout (with its provenance and hashes frozen before access), or obtain an explicitly revised evaluation protocol that accurately discloses prior exposure. Preserve the current partial Phase 3 artifacts for audit; do not restart training automatically.

## 2026-12-29 — Phase 9 pre-test provenance hard stop

- Phase 9 pre-test verification checked 37 provenance items. Thirty-six passed: the Phase C freeze-manifest hash; all other frozen artifact hashes including primary checkpoint/configuration, calibration, Stage5/Stage6, taxonomy, feature schema, test-artifact file hashes, baseline artifacts and evaluator; selected G1 HGB model hashes for seeds 43/44/45 on both datasets; and saved primary independent-test prediction-file hashes.
- One frozen-manifest entry failed: `scripts/phaseC_recovery_execute.py` (`phaseC_recovery_evaluator`) expected SHA-256 `5b20ab90ee76f3872e65fc0fc9e76402f8abc55719da9d0eae6f2f363d2ecd3d`, actual SHA-256 `a63b65debd48127e94825f5d51e205f877de33219dd6338f907be7ba231c8cb2`.
- This is a provenance-hash mismatch and therefore a hard stop under the revised one-go protocol. No independent-test feature arrays were loaded, no Phase 9 evaluation process was launched, and no metrics were computed. The saved primary prediction files were hash-checked only; they were not read or reused yet.
- Resources at the check: 5.59 GiB free RAM and 16.98 GiB free C: disk. The mismatch, not a resource limit, stopped Phase 9.
- Do not silently rewrite the old freeze manifest, rerun the one-shot evaluation, tune, retrain, or change thresholds. Reconcile the evaluator-script provenance and establish an auditable approved Phase 9 manifest before any test-feature access. Prior exposure of saved Phase C test results/predictions remains disclosed and cannot be represented as a fresh blind holdout.
