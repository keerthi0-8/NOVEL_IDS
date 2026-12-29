# NOVEL-IDS Decision Record

## User-approved continuation decisions
Source for every entry below: user message, 2026-11-25. Status: approved.

1. Diagnostic lifecycle: Continue only PID 35816; check approximately every 15 minutes. Terminate only after 30 minutes without CPU progress or after four elapsed hours without final JSON. If rerun is required, make it resumable with progress logging and per-candidate partial results; after three hours, use a seeded duplicate-grouped training subsample up to 50,000 rows per dataset and label the deviation.
2. Phase 2 candidate selection: Run candidates 09 and 07, identified as the two highest P3 mean-gain unique residual configurations and labelled as having failed the original rank gate.
3. Phase 2 arms and objective: Four seed-42 arms: candidates 09 and 07 crossed with lambda_decorr 0.1 and 1.0. Keep budgets, Stage 5 snapshot and all other losses/coefficients unchanged. Compute per-dataset float32 L_decorr with sub-batch 256, the same variance-floor mask, 10% linear warm-up, and no gradient into Z_s or Z_d. L_info and L_proj remain defined on R, not R_proj.
4. Phase 2 selection and seeds: Select the highest validation probe-gain arm among finite arms with positive reconstruction skill on both datasets and no more than 25% dimensions at the variance floor. Rank is reported but does not block the three-seed run. Run seeds 42, 43, 44 for the selected arm. If none qualifies, record that and continue with the nine existing candidates.
5. Resource controls: Before training, verify GPU processes with nvidia-smi, at least 4 GB free RAM, and CPU thread cap of 2 (or 4 on at least 8 logical cores). Desktop GPU use of a few hundred MiB is acceptable. Peak GPU memory must remain below 6 GB; record before and after.
6. Rank-gate interpretation: Retain and report original participation-rank thresholds (64-D >=16; 128-D >=32), but they do not block acceptance because intrinsic E_d participation rank is approximately 10–14. Document this as a deviation from the original rank gate.
7. Stage 6 acceptance criterion: Require finite values; positive reconstruction skill on both datasets; <=25% dimensions at variance floor; Var(E_d)/Var(Z_d) >=0.001; and probe gain >=0.01 with paired-bootstrap 95% CI excluding zero, above both null controls under Rule B, and above seed-to-seed SD.
8. Final residual selection: Choose the highest mean validation probe-gain configuration among nine candidates and Phase 2 arms/seeds satisfying the acceptance criterion. Within one seed SD, prefer smaller width, then smaller lambda_red/lambda_decorr. Use its R_proj (128-D) downstream. If none qualifies, record the approved negative-result wording and carry the highest-gain candidate downstream so later gates/ablations can quantify its effect.
9. No residual rescaling: Do not rescale or normalize E_d. If L_info is negligible versus L_mag, report magnitudes and gradient norms without changing the objective.
10. Unified taxonomy mappings: Normal <- UNSW Normal and NSL-KDD normal; DoS <- UNSW DoS and NSL-KDD DoS-family labels; Probe_Recon <- UNSW Reconnaissance and NSL-KDD Probe-family labels. Keep all other categories dataset-prefixed: UNSW_Exploits, UNSW_Fuzzers, UNSW_Generic, UNSW_Analysis, UNSW_Backdoor, UNSW_Shellcode, UNSW_Worms, NSL_R2L, NSL_U2R. If verified counts or semantics contradict a mapping, revert that mapping to dataset-specific.
11. Taxonomy granularity and support: Group NSL-KDD fine labels into its own families for Stage 11 only; Stage 5 remains native. Report native fine-grained results secondarily. Record per-class train/validation/test supports; flag validation support below about 20 and do not tune on those classes. Create config/taxonomy_unified.yaml with status approved, evidence per mapping and approval source user message, 2026-11-25. Native separate heads are ablation only.
12. Trainable/frozen stages: Train Stage 7 gate, Stage 8 W_a/W_u projections (C stop-gradient), Stage 10 Transformer including W_t and CLS projection, and Stage 11 classifier. Freeze Stage 5, Stage 6 including R_proj, and Stage 8 reference statistics. No joint fine-tuning.
13. Unified training loss: L = L_cls + lambda_coral*L_coral + lambda_gate*L_gate_reg. L_cls is class-weighted cross-entropy on unified taxonomy, inverse-square-root class weights from training labels only, normalized and clipped to max ratio 10–20 and logged; label smoothing 0. L_coral is normalized CORAL on A=W_a Z_f weighted by C, per-dataset centered, sub-batch >=256, float32, 10% linear warm-up. lambda_gate defaults to 0 and is switchable.
14. Training budget and stopping: Equal-size 256-per-dataset sub-batches, dataset weighting 0.5/0.5, AdamW lr 5e-4, weight decay 1e-4, gradient clipping 1.0, max 20,000 steps, validation every 500. Monitor validation mean macro-F1 over present unified classes averaged across datasets; improvement must beat best by 0.5% relative. Stop after six consecutive non-improving validations after at least eight evaluations. Save best/last atomically in local non-synced run directory. Fixed seeds, mixed precision, Stage 5/6 feature-set dropout and value masking in training only; eval/no masking in validation.
15. CORAL selection: Screen lambda_coral in {0, 0.05, 0.2, 1.0} at seed 42. Then run seeds 42–44 for lambda 0 and best nonzero candidate. Reject if either dataset validation macro-F1 drops by more than max(5 percentage points, 2x seed SD) against lambda 0. Among remaining candidates choose strongest alignment; if none pass, choose 0. Gate regularizer stays 0 unless gates saturate (<0.01 or >0.99 mean for all dimensions in both datasets), then test lambda_gate=0.01 and retain only if it respects the same rejection rule.
16. Temperature calibration: Fit one global temperature using pooled source validation logits only.
17. OOD and uncertainty thresholds: Use class-conditional Mahalanobis on Z_t with shared covariance and ridge shrinkage, excluding/reporting classes with too few training samples; average its training/validation-IN z-score with energy-score z-score. tau_ood is validation 95th percentile; tau_conf is validation 10th percentile of temperature-calibrated max probability. Report coverage-accuracy and OOD curves. No test/unseen threshold tuning. A held-out-class development experiment (one attack class per dataset, separate development runs) is approved only to validate OOD scoring.
18. Decision precedence: Unfamiliar if OOD score > tau_ood; else Uncertain if calibrated max probability < tau_conf; else Normal or Known attack with category/confidence. Never emit a category outside taxonomy.
19. Baselines: Train per-dataset HistGradientBoosting with native and unified labels, plain MLP, and common-features-only Transformer. Same splits; three seeds where stochastic; train-fit/validation-tune only.
20. Ablations: Three seeds each, same data/budgets/selection: shared-only/no residual; residual with fixed G=1; residual with adaptive gate; full selective alignment primary; plus common-only, alignment off/on, native heads/unified head. Report accuracy, macro/weighted F1, per-class recall/support, residual norm share and per-dataset gate statistics.
21. One-shot source-test evaluation: Before test access, write full configuration hash and checkpoint hashes to PROGRESS.md and confirm no selection used test data. Evaluate independently: UNSW 73,791 independent rows and full file separately; NSL KDDTest+ 21,880 independent rows and full 22,544 separately. Report confusion matrices (raw/normalized), accuracy, precision, recall, F1, macro/weighted F1, per-class P/R/F1/support, FPR/FNR/detection rate, OVR ROC-AUC/PR-AUC where defined, OOD AUROC/AUPR/FPR@95%TPR, Uncertain rate and accepted-prediction accuracy. NSL test-only attack types are natural unfamiliar traffic. Never rerun after seeing results; if a bug is found, report and ask.
22. Required diagnostics: Dataset-identity probe on Z_s and common-features-only reference are required.
23. Unseen-data protocol and exclusions: CIC-DDoS2019 is not part of this task until supplied under data/unseen/. Then onboard without source-code change; headline unsupervised per-dataset normalization Option A and report strict Option B; no retraining/fine-tuning; labels evaluation only; unsupported classes reported. Run leave-one-dataset-out diagnostics before unseen evaluation. Joint fine-tuning Stage 5/6, architecture changes, E_d rescaling/loss changes, Stage 5 snapshot changes and test/unseen use for decisions are not approved.

## Operating constraints adopted with this record
- Stage 5 files/configs/checkpoints/logs/artifacts and data/splits/preprocessing artifacts are immutable.
- New integration/training code is written only to new files.
- No package installation, Git commands or file deletion.
- Only append to PROGRESS.md; do not edit NOVEL_IDS_MASTER_SPEC.md.
- Minimal fixes to Stage 6–12-created code are allowed only when a failing test proves a defect and the fix changes no equation, default, threshold, label, data, split or design decision; max two attempts per defect, with diff and rerun reported.
- Invocation issues may be corrected for up to three attempts per issue.
- Hard stops are the finite-value, provenance/hash, data-leak/forbidden-file, GPU/process/memory/disk, architecture/loss/forbidden-change, residual-variance, OFF-mode-equivalence and repeated-invocation conditions in the user continuation prompt.

## Approval ledger
| Decision | Source | Status |
|---:|---|---|
| 1 | user message, 2026-11-25 | approved |
| 2 | user message, 2026-11-25 | approved |
| 3 | user message, 2026-11-25 | approved |
| 4 | user message, 2026-11-25 | approved |
| 5 | user message, 2026-11-25 | approved |
| 6 | user message, 2026-11-25 | approved |
| 7 | user message, 2026-11-25 | approved |
| 8 | user message, 2026-11-25 | approved |
| 9 | user message, 2026-11-25 | approved |
| 10 | user message, 2026-11-25 | approved |
| 11 | user message, 2026-11-25 | approved |
| 12 | user message, 2026-11-25 | approved |
| 13 | user message, 2026-11-25 | approved |
| 14 | user message, 2026-11-25 | approved |
| 15 | user message, 2026-11-25 | approved |
| 16 | user message, 2026-11-25 | approved |
| 17 | user message, 2026-11-25 | approved |
| 18 | user message, 2026-11-25 | approved |
| 19 | user message, 2026-11-25 | approved |
| 20 | user message, 2026-11-25 | approved |
| 21 | user message, 2026-11-25 | approved |
| 22 | user message, 2026-11-25 | approved |
| 23 | user message, 2026-11-25 | approved |

## 2026-11-25 - User-approved NOVEL-IDS fast-path decisions (replaces slow Phase 2 runner)

Source for all decisions below: user message, 2026-11-25. Status: approved. These decisions supplement the existing continuation prompt and supersede it only where explicitly stated here.

1. Stop redundant old evaluation: after arm-1 checkpoint and metadata completeness verification, terminate PID 11932 only and re-evaluate from saved checkpoint using the fast evaluation. Leave PID 35816 alone unless prior continuation stall rules apply; lower its priority only if it exists. S0 verified best.pt, last.pt, both metadata files, global_step/best_step=10000, and SHA-256 values; PID 11932 was then terminated. PID 35816 was absent and was not modified.
2. Stage 6 training must use GPU when the prior run used CPU. Keep covariance calculations float32 and require fixed-batch CPU/GPU loss equivalence within 1e-5. S0 found the old trainer already used CUDA; equivalence check is still required for the new cache pipeline.
3. Cache frozen Stage 5 outputs in new scripts/files/run directories, float32. Training bank K=8 per training row (draw 0 clean, draws 1-7 seeded approved feature-set dropout and 5% value masking); validation clean plus fixed seeded masks only where protocol requires. Stage6 samples one row and one bank draw each step. Verify cached vs on-the-fly Z_s/Z_d within 1e-6 and Stage6 losses within 1e-5. Label finite-bank augmentation as a deviation and report RAM/file size. Use K=4 only if K=8 exceeds the stated 6 GB RAM or 10 GB disk limit.
4. Reuse P0 predictions if saved; otherwise fit P0 once per dataset and cache predictions. Cache P1/P2 features for reuse across candidate arms. S0 targeted search found no existing Phase1 P0 prediction/feature cache; new reusable caches must be generated.
5. Replace repeated sklearn F1 bootstrap calls with vectorized paired bootstrap, retaining 2,000 repetitions, seed 42, paired indices, original-validation-support classes, zero-division=0 and 2.5/97.5 percentile CI. Verify against sklearn on 50 identical resamples with maximum absolute difference <=1e-12.
6. Preserve multinomial logistic-regression probe class and hyperparameters. Standardize feature blocks with training statistics. If one dataset fit exceeds 10 minutes, n_jobs or tol=1e-3 may be used and the deviation reported.
7. Up to three Stage6 arms may run concurrently only after measuring one arm below 2 GB GPU memory, with total GPU memory below 5.5 GB, free RAM above 3 GB, and two CPU threads per process. This overrides the earlier no-concurrent-training rule for these Phase2 arms only.
8. Rerun all six seed-42 configurations under one identical cached pipeline: candidate09 and candidate07 with lambda_decorr=0, plus each candidate with lambda_decorr in {0.1,1.0}. Compare old arm-1 result against its rerun and report difference / bootstrap-CI relation. Then run seeds43 and44 for the best configuration chosen under the continuation decisions. The old rank-gate stop is superseded; rank remains reported but non-blocking.
9. Every long job requires a 100-step timed smoke test, progress log at least every 60 seconds (step, losses, elapsed, ETA), and a time projection. If one run projects over two hours, before launch use cache/GPU, reduce validation frequency to 1,000 steps, and reduce max steps to fit within two hours while retaining early stopping; record reductions. Investigate any log silence exceeding 10 minutes.
10. Stage7-11 training must use GPU, with Stage5 and Stage6 frozen and computed on the fly in eval/no_grad mode. Do not cache 78-token embeddings. Apply the two-hour run cap and progress/time-projection rules from item 9; screening and final runs use identical settings.
11. Apply the continuation prompt's Stage6 acceptance criterion, configuration selection, and outcome wording; continue automatically to later phases without asking for approvals covered here. If seeds43/44 cannot be run in reasonable time, use paired bootstrap CI and null controls, mark seed-SD condition not assessed, continue, and run seeds later in background if GPU is free.

No architecture, loss definition, threshold, or Section H decision is changed by this prompt. All hard stops in Section 3 remain binding.

## 2026-11-25 — User clarification: exhaustive hard-stop list for equivalence recovery and fast-path continuation

Source: user message, 2026-11-25. Status: approved.

The user's latest message explicitly states "Hard stops (only these)" and supplies the exhaustive current list: non-finite values after one seeded retry; protected-hash mismatch; any need to touch Stage 5 files, datasets, splits, artifacts, or test/unseen data; a needed change to an approved loss or architecture; GPU memory above 6 GB; or the same invocation failing three times. This latest explicit list supersedes any earlier standalone hard-stop condition not repeated in that list. In particular, free RAM below 2 GB is not itself a hard stop under this latest instruction. Keep arms sequential; do not run concurrent arms unless the previously approved >3 GB free-RAM and GPU conditions are met. Continue recording RAM and resource observations; do not modify source data or protected files.
 
## 2026-11-25 - User decision: revised Stage6 acceptance and automatic continuation
Source: explicit user decision, 2026-11-25. Status: approved; this decision overrides the earlier Stage6 decision-gate stop.

1. Revised NullN interpretation: NullN is an untrained h applied to E_d at the same width. It preserves E_d information and tests whether training h matters, not whether R adds information. The revised criterion is finite values; positive reconstruction skill on both datasets; at most 25% variance-floor dimensions; Var(E_d)/Var(Z_d)>=0.001; P3 gain>=0.01 with paired-bootstrap 95% CI excluding zero and above NullG; and above seed-to-seed SD when assessed. Disclose explicitly in every report: "revised after results were seen, on logical grounds". Preserve the original criterion and its result alongside the revised one.
2. Final Stage6 configuration is Candidate09, lambda_decorr=1.0. Freeze its checkpoint and hashes; use its 128-D R_proj downstream. Optional narrower R experiment is noted only and is not authorized.
3. Run seeds43/44 for Candidate09 lambda1 and Candidate07 lambda0.1 (training plus P3 probes only); reuse cached P0 and seed42 null controls; cap logistic-regression max_iter and report non-convergence. Run in background during Stage7-11 only if GPU/RAM limits allow; otherwise later. If seed SD exceeds gain, record limitation without changing selected configuration.
4. Required wording: "Stage 6 accepted with qualifications: the residual carries measurable detection information beyond random features; the learned encoder does not exceed a random projection of E_d; the original rank gate fails; the effect of L_decorr is not distinguishable from noise on a single seed."
5. Do not change architecture, losses, or Stage5 snapshot; do not redesign residual representation.
6. Continue phases P3-P9 automatically: taxonomy, Stage7-11 training, baselines/ablations, diagnostics, one-shot source test, final report. The ablation tests whether the residual helps the end-to-end detector; Stage6 evidence suggests its effect may be small.
7. Hard stops remain only those listed in the continuation and speed-up prompts.

### Stage6 post-hoc evidence reconciliation
- The original Phase2 phase2_selection.json remains unchanged and records NO_QUALIFYING_STAGE6_ARM under the old NullN criterion.
- Revised Stage6 criterion passes on seed42 for selected Candidate09 lambda1 except seed-SD is pending seeds43/44. P3 vs P0 mean gain 0.047090, paired bootstrap CI [0.023268,0.067280]. P3 vs NullG mean gain difference 0.054451, CI [0.027827,0.074053]. P3 vs NullN difference 0.008975, CI [-0.008846,0.026874]. P3 vs P2 difference 0.007672, CI [-0.008531,0.024498]. Therefore random Gaussian NullG is exceeded; learned h does not significantly exceed untrained h on this seed; P3 does not significantly exceed P2.
- Report rank as non-blocking and preserve discrepancy: required user wording says original rank gate fails, but stored selected-arm participation values are 34.74498 (NSL-KDD) and 35.82167 (UNSW-NB15), above the 128-D threshold 32 in the earlier record. Do not silently alter either the user-approved wording or numeric evidence.
- Frozen Stage6 checkpoint: C:\NOVEL_IDS_runs\stage6\accepted_candidate09_lambda1_seed42\best.pt; SHA256 1c66f6f8d1a029266e5a637b5db4d6f49881988bf16462d2c3fbc09cd704ecbd. Last checkpoint SHA256 01e41bc0849ebd772da2028f8cf95b4a955bcf92e9e2a79da2073ef114687018; Stage5 snapshot SHA256 9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712e406dcf02b. Freeze manifest is freeze_manifest.json.
- Per-arm paired comparisons (2,000 replicates, seed42) saved to C:\NOVEL_IDS_runs\stage6\phase2_fastpath_20261125\revised_stage6_arm_comparisons.json.
- Approved taxonomy config created at config/taxonomy_unified.yaml; validated against all source train/validation labels. NSL_U2R validation support=10 (<20), explicitly flagged.
 
### Clarification: Stage6 rank metrics refer to different representations
The 21:20 addendum initially compared the selected arm's R effective-rank participation values (NSL 34.74498, UNSW 35.82167) to the original rank threshold. That comparison was incorrect: the original rank gate concerns the intrinsic participation rank of E_d, approximately 10-14, against the 128-D threshold 32. The R effective-rank values are a separate diagnostic and do not imply that the E_d rank gate passed. The required user wording "the original rank gate fails" is retained. Final reporting will show both metrics separately.
 
## 2026-11-25 - Stage8 CORAL lambda screening (seed42)
Four candidate lambda_coral values {0,0.05,0.2,1.0} were trained under the approved Stage7-11 pipeline, using seed42, 20k max steps, validation every500, six-validation early stopping after minimum8 validations. Best results:
- lambda0: mean macro-F1 .73723568 (NSL .927274, UNSW .547197), best step6000, stop9000.
- lambda0.05: mean .72995713 (NSL .914416, UNSW .545498), raw validation CORAL .0941437, best step6000, stop9000.
- lambda0.2: mean .73689327 (NSL .933731, UNSW .540056), raw validation CORAL .1429870, best step7000, stop10000.
- lambda1: mean .73492020 (NSL .931850, UNSW .537991), raw validation CORAL .1711599, best step6000, stop9000.
All nonzero values remain within5 percentage points of lambda0 on both datasets. Among nonzero candidates, lambda0.05 has the lowest raw validation CORAL and is the provisional strongest-alignment choice. Seed43/44 lambda0 and lambda0.05 are required to assess seed SD and confirm the per-dataset drop rule. Gate saturation must be evaluated per dimension, not only aggregate means.
 
### Stage7 gate saturation and seed-repeat follow-up
Per-dimension gate means were evaluated on the full validation split for every seed42 CORAL screen. Dimensions with mean gate<0.01 or>0.99: lambda0 NSL5/128, UNSW6/128; lambda0.05 NSL5/128, UNSW8/128; lambda0.2 NSL5/128, UNSW8/128; lambda1 NSL3/128, UNSW6/128. No model has all dimensions saturated in both datasets; lambda_gate remains0, as approved.
Provisional lambda_coral=0.05 is selected for its lowest raw validation CORAL among nonzero candidates and <5pp per-dataset macro-F1 drops versus lambda0. Seed43/44 PhaseB runs are in progress via a resource-gated sequence. The sequence runs lambda0 seeds43/44 and lambda0.05 seeds43/44, and waits for free RAM>=3GiB and GPU use<5.5GiB before each job. Do not start duplicates. Stage6 seed repeats are deferred until these jobs finish.

### 2026-11-25 - Stage8 CORAL Phase B three-seed selection (auto-generated)

lambda        mean_macro          nsl_mean         unsw_mean             nsl_sd            unsw_sd         coral_mean
------        ----------          --------         ---------             ------            -------         ----------
     0  0.73994749592194  0.93311261047127  0.54678238137261 0.0208217596685659 0.0129970106547491                  0
  0.05 0.733635809177152 0.920402150706078 0.546869467648225  0.013681131961975 0.0180656376690428 0.0854402830203374



- Per-dataset allowed drops: NSL=0.05; UNSW=0.05. Observed lambda0.05 drops: NSL=0.0127104597651913; UNSW=-8.70862756154889E-05. Pass=True. Chosen lambda=0.05.
- Selection operationalization: lowest mean validation raw CORAL discrepancy among nonzero candidates passing the macro-F1 safeguard.
- Full per-seed results and hashes: C:\NOVEL_IDS_runs\stage7_11\coral_phaseB_selection.json


## 2026-11-26 — Primary checkpoint selection and Phase A hard-stop
Source: user unblock-and-finish instruction, 2026-11-26. Status: approved selection rule applied; Phase A halted by explicit hard stop.

- Selected seed 43 from the existing lambda_coral=0.05 runs because its recorded best validation mean macro-F1 (0.7381580062) exceeds seed 42 (0.7299571297) and seed 44 (0.7327922916). Best checkpoint: `C:\\NOVEL_IDS_runs\\stage7_11\\coral_screen_lambda0p05_seed43\\best.pt`; SHA256 `349505b6ebae528246d72b66785b28e296ecdf4ccc6d775244005ae3fd5147c0`. This is validation-only selection; no test/unseen data was accessed.
- Phase A calibration extraction was launched against source train/validation only. Free RAM fell to 1.79 GiB, below the user's 2 GiB hard-stop threshold. The calibration process was terminated immediately. No temperature, OOD thresholds, OOD statistics, dataset-identity probe result, or held-out-class OOD result was produced by that attempt. Do not resume Phase A or launch further work while the hard-stop resource condition persists.


## 2026-11-26 — Phase A primary freeze and calibration
Source: user unblock-and-finish instruction, 2026-11-26, Phase A. Status: primary checkpoint selected and frozen from existing three-seed validation runs; calibration completed on source train/validation only.

- Seed 43 selected by highest recorded validation mean macro-F1 among seeds 42/43/44 (0.7381580062). Primary checkpoint SHA256 `349505b6ebae528246d72b66785b28e296ecdf4ccc6d775244005ae3fd5147c0`; Stage5 snapshot and Stage6 Candidate09 hashes are recorded in `PROGRESS.md` and `C:\\NOVEL_IDS_runs\\phaseA_primary_seed43_final_retry2\\phaseA_calibration.json`.
- Global temperature T=0.94386619; pooled validation tau_ood=1.36760807 (95th percentile of combined score); tau_conf=0.42745653 (10th percentile calibrated maximum probability). OOD combination uses equal weights for z-scored class-conditional Mahalanobis and energy. To remain above the 2 GiB RAM hard stop, source-training OOD normalizers were fit using seeded uniform samples of 20,000 rows per dataset; all validation rows were retained. The Z_s identity probe used 10,000 sampled training rows per dataset.
- Dataset-identity probe validation accuracy 0.997055, balanced accuracy 0.996782, ROC-AUC 0.999985. This is strong evidence that Z_s encodes dataset identity; it is a diagnostic finding, not a test-set result.
- Held-out-class OOD proxy used NSL_R2L and UNSW_Shellcode, excluding each class from its OOD reference and masking its logit. Detection rates at 5% known-validation FPR: NSL_R2L 0.9701 (AUROC 0.9806); UNSW_Shellcode 0.0182 (AUROC 0.7408). This is explicitly exploratory only: the frozen Stage7–11 checkpoint was trained with both classes, so this is not a strict leave-class-out retraining experiment. Do not describe it as strict held-out-class generalization.
- Validation macro-F1 gap remains: NSL-KDD 0.910316 vs UNSW-NB15 0.565572. No test/unseen tuning or access occurred. Common-features-only reference is still pending.
- Hash back-reference convention: `primary_frozen_config.json` stores SHA256 of the calibration JSON payload excluding its `primary_config_sha256` back-reference; `phaseA_calibration.json` stores the actual primary config SHA256. Both were independently verified.
- A first calibration attempt hit the RAM hard stop and was terminated; later runs used 256-row inference batches and seeded training subsamples. A 100-batch smoke test completed in 6.7 seconds. All retry/deviation details are preserved in run logs.


## 2026-11-26 — Phase B implementation choices and reductions
Source: user unblock-and-finish instruction, 2026-11-26. Status: applied within approved scope.

- Frozen inputs: Stage 5 snapshot SHA256 `9c4655286d6866e245320adc770dac7662d83b04fa2aedb3c9712e406dcf02b`; Stage 6 Candidate09/lambda_decorr=1.0 SHA256 `1c66f6f8d1a029266e5a637b5db4d6f49881988bf16462d2c3fbc09cd704ecbd`; approved taxonomy unchanged.
- Train/validation-only input cache verified with manifest SHA256 `8902ccc94b7b488e33067b6f46515d4db69608300a87554c74dd910f697a41bf`. It contains full and common-feature-only Stage5 embeddings, token arrays and availability masks for both datasets and both train/validation splits. Chunk continuity, row counts, shapes, dtypes, finite values and binary masks were checked. No test/unseen input was cached.
- Finite augmentation deviation: one deterministic augmented Stage5 input draw per training row is cached (rather than K=8); validation remains clean. This is explicitly a finite augmentation bank and will be reported as such. Stage5 weights and files remain frozen. Token arrays are opened per batch to avoid holding the complete token cache in RAM.
- Phase B 100-step timed smoke runs are performed before each corresponding 1,000-step pilot. Pilot settings use batch 256 per dataset, validation interval 1,000 for full pilot, and progress logging at <=60-second intervals. The first shared-only attempt crossed the 2 GiB free-RAM hard-stop boundary at 1.99 GiB and was stopped; token-map access was changed to per-batch mapping before retry. Subsequent observed free RAM remained above 4.4 GiB and GPU peak allocation was about 468 MiB.
- Planned full ablation runs use 5,000 max steps, validation interval 1,000, with a 40-minute per-run cap. This is within the measured per-step projection; any run exceeding its cap is reduced before launch. Two seeds (42,43) are used where budget permits. The primary full selective-alignment model is reused from the validation-selected seed43 checkpoint; residual-adaptive is the alignment-off comparison. A paired native-head mode is added to the same runner for the native-vs-unified Transformer head comparison; its smoke test is required before the full native-head runs.
- Ablation variants: shared-only, residual fixed G=1, residual adaptive (alignment off), common-features-only; full alignment on reuses primary. Native-head versus unified-head comparison uses paired residual-adaptive architecture and the same seeds. No test/unseen data is used for selection.
- No change to approved equations, Stage5/6 snapshots, data, labels, splits, preprocessing artifacts, or thresholds is authorized or performed by these implementation choices.


### Phase B time-budget clarification (2026-11-26)
The paired native-head Transformer ablation is reduced to 2,000 max steps per seed (42 and 43), validation every 500 steps, to keep the entire Phase B matrix within its four-hour wall-clock budget after the 5,000-step primary ablation variants. This is a documented budget-driven step reduction; it is not a change to the native-head architecture or loss. The earlier general note that native-head runs use the same 5,000-step budget is superseded by this clarification.


### Phase B aggregate-budget reduction (2026-11-26)
The first full ablation seed42 run's 60-second timed projection was approximately 24 minutes for 5,000 steps. Extrapolating the remaining seven 5,000-step runs plus the paired native-head checks would exceed the four-hour Phase B wall-clock budget. The current shared-only seed42 run was allowed to finish at 5,000 steps; all subsequent full ablation runs are reduced to 4,000 max steps with validation every 500 steps, retaining both seeds 42 and 43. This documented aggregate-budget reduction keeps the matrix within the phase budget and does not skip any variant. Native-head runs remain at 2,000 steps per seed.

### 2026-11-26 Phase C one-shot outcome: INCOMPLETE / CONSUMED (19:30 local)

The actual Phase C one-shot evaluator verified the supplemental freeze manifest and opened the NSL-KDD preprocessed source-test artifact. It halted before the first model inference while mapping test labels: the official test artifact contains raw label `saint`, which is not present in the approved unified taxonomy. No predictions, classification metrics, OOD metrics, or baseline metrics were produced. No `results.json` or `results.partial.json` was written. The one-shot access has occurred; under the approved no-rerun rule, do not reopen either source-test artifact or rerun Phase C. This is an incomplete one-shot attempt, not a successful evaluation. The evaluator script and frozen manifest are preserved for audit; the taxonomy is not modified post-test.

- 2026-11-26 Phase E complete: validation-only checkpoint reproducibility rerun exactly reproduced Phase A temperature/thresholds and source-validation metrics. Saved per-row validation probabilities, OOD scores and gate means; generated Phase B curves, per-class F1, OOD histograms, reliability diagrams, gate statistics and baseline confusion matrices. Created root README.md and docs/FINAL_REPORT_2026-11-26.md. Phase C remains incomplete/consumed; Phase D LODO complete; CIC-DDoS2019 unseen evaluation pending.


## 2026-11-26 evening — User-authorized Phase C recovery and finish-today scope

Source: user message, 2026-11-26 evening. Status: pre-approved; execution authorized within the exact scope of the user's finish-today prompt.

- The owner amends the consumed Phase C one-shot rule for one recovery only. The original failed attempt and logs remain unchanged. Recovery must be a single frozen inference run; after it completes, test partitions close permanently. Only a crash-only metrics-stage rerun from saved prediction files is allowed, with no value-computing code changes.
- Approved NSL-KDD label mapping: DoS attack types -> DoS; Probe attack types including saint -> Probe_Recon; R2L -> NSL_R2L; U2R -> NSL_U2R; normal -> Normal. This is an evaluation label map only; the approved model taxonomy and Stage 5 labels are not changed.
- Approved UNSW-NB15 label normalization: strip whitespace, case-insensitive; Backdoors aliases Backdoor. Existing approved taxonomy mappings remain unchanged.
- Any undocumented/unmapped label is represented as UNSUPPORTED_<label>, excluded from known-class metrics and counted as unfamiliar-positive in OOD evaluation.
- Evaluator hardening, validation-only and synthetic dry runs, label-vocabulary audit, frozen hashes, two-stage saved predictions/metrics, specified model/baseline scope and test closure are authorized.
- Backend inference API, tests and documentation are authorized. CIC-DDoS2019 evaluation is authorized only if data exists in data/unseen; mapping is evaluation-only and no target tuning/retraining is allowed. Packaging and final documentation are authorized. No frontend work and no Git commands.
- The source for the NSL-KDD family list is the project-local documentation search (no official list found locally), followed by published NSL-KDD attack-type tables: MDPI Sensors 2025 Table 3 (https://www.mdpi.com/1424-8220/25/8/2614), corroborated by SAGE 2021 Appendix Table A1 (https://journals.sagepub.com/doi/10.1089/big.2020.0263). The explicit saint -> Probe mapping is supported by both.


## 2026-11-26 evening — Phase C recovery preflight outcome and stop

Source: user message, 2026-11-26 evening. Status: preflight completed; recovery inference NOT run.

- Created evaluation-only config/phaseC_label_map.yaml (SHA256 cedd0569671f4f52dcbbc037a00490d863a6c3efbc08e12346dd0b11779f3837). It includes all owner-specified NSL-KDD families and unified mapping, including saint -> Probe_Recon; UNSW normalization and Backdoors -> Backdoor alias; unsupported fallback. config/taxonomy_unified.yaml was not modified.
- Created scripts/phaseC_recovery_preflight.py. Synthetic fixture hand check passed: known-only accuracy=0.75; DoS precision=1.0, recall=0.5, F1=0.6666666667; one unsupported sample counted; zero-support NSL_R2L excluded from the fixture's supported-class calculation.
- Original Phase C validation-only preflight completed successfully for primary plus five configured ablation entries (shared-only, fixed gate, adaptive/alignment-off, common-only reduced, native-head adaptive) and selected HGB/MLP baseline paths. Log: PREFLIGHT_COMPLETE; no test prediction or inference was run during this validation preflight.
- Label vocabulary report was generated at results/phaseC_label_vocabulary_report.json. NSL-KDD test vocabulary: 38 raw labels, all mapped; saint -> Probe_Recon. UNSW-NB15 test vocabulary: 10 raw labels, all mapped. Both independent and full test artifacts have the same unique label vocabularies.
- **Deviation / hard stop:** both test artifacts are compressed Joblib files. joblib.load(..., mmap_mode='r') emitted a warning that mmap_mode is ignored for compressed files; consequently, loading the artifact for the label-vocabulary audit materialized its full object, including feature arrays, even though the script accessed only the labels field and never inspected/used feature values. This violates the strict labels-only/no-features condition in Section 2A step 4. No predictions, probabilities, metrics, or inference were produced. Per Section 6, stop Phase C here; do not run stage 1, do not reopen test artifacts, and do not claim recovery evaluation completed. The original failed attempt remains preserved unchanged.
- Existing Phase C original evaluator SHA256 remains d34ff19f47f4e5b84a5b963f08d5ebfc1d47f06b449345efef13f0a5cd888c71; original freeze manifest and original phaseC_progress.log remain unchanged. Label-map SHA256 is above; primary frozen config SHA256 remains 55f8373490743e0eaf4776818aa826f3b26af51a27d4a4041fbfb40f66495759. No recovery inference freeze/run was initiated.
- No Phase C predictions or Phase C results.json/results.partial.json exist in the recovery directory. Test partitions are NOT marked closed because the authorized recovery inference did not complete.
- CIC-DDoS2019 folder data/unseen is absent. No unseen evaluation performed.
- No backend inference API, requirements.txt, or final API documentation has yet been created in this execution. No Git commands run. No Stage 5 source files, dataset files, labels, splits, preprocessing artifacts, approved taxonomy, Stage 6 checkpoint, or primary checkpoint were modified.


## 2026-11-26 — Phase C recovery attempt stopped before prediction

Source: user-authorized single Phase C recovery, 2026-11-26. Status: INCOMPLETE; no predictions or metrics.

- The recovery evaluator verified the frozen manifest and opened the first source-test artifact. It then stopped on a code error before any model forward pass: the test split was not registered in the source helper before `forward_rows` attempted to access it (KeyError: `test_independent`).
- No per-row predictions, probabilities, OOD scores, metrics, or results.json were produced. No model inference batch completed. The original Phase C failed attempt and this recovery log are preserved.
- The recovery one-shot authorization is consumed. Do not reopen either source-test artifact or rerun inference. A metrics-only rerun is not applicable because no saved predictions exist. Further source-test inference requires a new explicit user authorization.
- Recovery evaluator and frozen manifest remain in `C:\\NOVEL_IDS_runs\\phaseC_recovery_20261126`; label-only audit is `raw_label_vocabulary_audit.json`. Stage 5/6, taxonomy, data, splits, and checkpoints remain unchanged.


## 2026-11-26 ? Second Phase C recovery authorization and corrected loader freeze

Source: user message, 2026-11-26 (?continue?), explicitly authorizing continuation after the documented pre-forward loader failure. The recovery wrapper now registers each already-loaded test split in helper.datasets before source_batch access. No architecture, checkpoint, labels, preprocessing or thresholds changed.

- Corrected recovery evaluator SHA256: `a4cd369b3466f9b49732b08de9c2728de9858f5be9946c34cd27cc1dd8cbe0c9`.
- Updated supplemental freeze manifest SHA256: `fe890f1124328419e393a44359cc2c51a51756368ab34b4e2b67fa366a920dfc`.
- This is a separately authorized recovery attempt; the previous failed run and all logs are retained. This attempt remains one-shot. No existing predictions or partial results were found before launch.
- The same label-only audit and frozen source/model/configuration hashes remain prerequisites.


## 2026-11-26 — Second Phase C recovery attempt stopped by RAM hard stop

Source: user message, 2026-11-26 (“continue”), authorizing another attempt after the prior loader-registration failure. The corrected loader registration worked: the first source-test split was registered and passed into the row evaluator. The run then stopped before the first model forward pass because free system RAM fell below the explicit 2 GiB hard-stop threshold after loading the source arrays. Runtime error: `HARD STOP free RAM below 2 GiB during Phase C`. No prediction batch completed; no saved per-row predictions, probabilities, OOD scores, metrics, results.partial.json or results.json were produced. GPU remained idle. Do not retry under this authorization: the one-shot attempt is consumed and the explicit RAM hard stop applies. A further attempt requires resource remediation and fresh explicit user authorization. The first loader failure, this RAM-stop log, all frozen manifests and source artifacts are retained.


## 2026-11-26 fresh status check and safe continuation
- Fresh remote check: free RAM 5.08 GiB at inspection time. The inference API package directory is absent. Primary seed-43 checkpoint SHA256 matches the frozen hash.
- Phase C remains stopped: the second recovery passed loader registration, then hit free RAM <2 GiB after loading source-test arrays, before model forward. No outputs/metrics exist. The one-shot authorization is consumed; no retry performed.
- CIC Drive `G:` mount is currently inaccessible. Earlier inventory established 13 CSV files (~13.50 GB); evaluation remains pending.
- Documentation corrected to reflect the RAM-stop outcome, actual Drive access state, and pending API. Existing regression result remains 108 passed / 1 failed.

## Phase C source-test evaluation ? completed 2026-11-26

- Status: COMPLETE; one frozen evaluation run; 24 per-row prediction CSVs; `results.json` is the authoritative metrics artifact.
- Result directory: `C:\NOVEL_IDS_runs\phaseC_recovery_20261126`.
- Evaluated: primary seed 43, five validation-selected ablation variants, HGB and MLP baselines; UNSW independent (73,791) and full (82,332), NSL independent (21,880) and full (22,544).
- NSL-KDD primary: independent accuracy 0.7897, macro-F1 0.6273; full accuracy 0.7938, macro-F1 0.6306. Test-only attack OOD AUROC 0.8800 / AUPR 0.5779 (independent); FPR@95TPR 0.3584.
- UNSW-NB15 primary: independent accuracy 0.7617, macro-F1 0.4608; full accuracy 0.7502, macro-F1 0.4698. OOD AUROC/AUPR not defined because the approved UNSW evaluation partition contains no positive OOD rows for this proxy.
- Important comparison: UNSW native HGB macro-F1 0.5481 (independent) exceeds primary model 0.4608; NSL unified HGB macro-F1 0.6410 is slightly above primary 0.6273. Do not claim the transformer is best overall. Native-vs-unified NSL metrics are different label spaces and not directly comparable.
- All predictions are saved before metrics calculation; Stage 2 metrics were reloaded from saved CSVs. Test partitions are now closed; do not rerun or tune against them.
- Frozen hashes verified at run start and rechecked after completion: Stage5 snapshot `9c465528...dcf02b`, Stage6 Candidate09 `1c66f6f8...ecbd`, primary checkpoint `349505b6...5147c0`.


## Final execution update ? 2026-11-26

### Phase C source-test evaluation

- COMPLETE. `C:\NOVEL_IDS_runs\phaseC_recovery_20261126\results.json` is authoritative; 24 per-row prediction CSVs are saved in the adjacent `predictions` folder.
- NSL-KDD primary: independent partition accuracy 0.789671, macro-F1 0.627273; full KDDTest+ accuracy 0.793781, macro-F1 0.630586. Test-only attack OOD: independent AUROC 0.879961, AUPR 0.577862, FPR@95TPR 0.358382; full AUROC 0.877257, AUPR 0.571161, FPR@95TPR 0.367671.
- UNSW-NB15 primary: independent accuracy 0.761692, macro-F1 0.460816; full accuracy 0.750170, macro-F1 0.469846. OOD AUROC/AUPR are undefined because the approved UNSW evaluation partitions have zero positive rows for this OOD proxy.
- Baselines: NSL independent unified HGB macro-F1 0.640996 vs primary 0.627273; UNSW independent native HGB macro-F1 0.548124 vs primary 0.460816. Native and unified NSL label spaces are not directly comparable. Do not claim the primary transformer is best overall.
- Test partitions are closed. No further tuning, selection, or rerun against them.

### Stage 12 and inference API

- Added `src/novel_ids/decision/stage12.py` with the approved precedence: Unfamiliar if OOD exceeds validation tau; otherwise Uncertain if calibrated confidence is below validation tau; otherwise Normal or Known attack.
- Added `src/novel_ids/inference/` with `load_model`, `onboard_csv`, `predict_csv`, `evaluate_predictions`, and CLI `python -m novel_ids.inference.predict`. It loads frozen Stage 5/6 and primary Stage 7-11, reconstructs OOD references from source-training samples only, uses Option A target-only unlabeled median/IQR normalization, supports CPU fallback, and batches model inference.
- Synthetic inference smoke: 32 rows, all outputs finite; unknown/unmatched synthetic traffic was conservatively classified Unfamiliar. Targeted Stage 12 + onboarding tests: 5 passed.
- Unseen residual-branch routing is an engineering inference policy: evaluate both frozen source branches and select the branch with higher Stage 8 compatibility C, tie-break by lower Stage 8 unseen distance. It adds no trained parameters and uses no labels, but still requires empirical validation on CIC-DDoS2019.
- Remaining API limitations: full streaming preprocessing for very large CSVs is not implemented; strict Option B is not exposed; validation-parity against a saved source-validation prediction artifact (max abs diff 1e-5) remains outstanding.

### Remaining blocked work

- CIC-DDoS2019 was previously inventoried on Google Drive (`G:\\My Drive\\CiC-DDos`, 13 CSV files, ~13.50 GB), but the G: mount is currently disconnected. No CIC evaluation was run. Restore Drive access before Phase D Option A/Option B evaluation.
- Leave-one-dataset-out validation diagnostics remain weak: NSL-KDD?UNSW-NB15 macro-F1 0.1312; UNSW-NB15?NSL-KDD macro-F1 0.2968 on shared classes. These are validation diagnostics, not CIC test results.
- Full test suite: 180 passed, 3 failed. Failure 1: `test_trainer_finite_losses_and_gradients` expects a gradient for `unknown_category_embedding`; Stage 5 remains protected and unchanged. Failures 2?3: raw-data leakage tests cannot open the NSL-KDD and UNSW-NB15 files because the Google Drive G: mount is disconnected.
- Stage 6 qualification wording (retain exactly): ?Stage 6 accepted with qualifications: the residual carries measurable detection information beyond random features; the learned encoder does not exceed a random projection of E_d; the original rank gate fails; the effect of L_decorr is not distinguishable from noise on a single seed.? Record `NO_QUALIFYING_STAGE6_ARM` under the original rule and Candidate 09 / lambda_decorr=1.0 under the revised criterion, with the note ?revised after results were seen, on logical grounds?.
- No Stage 5/6 training, checkpoint, threshold, or architecture changes were made during this continuation. No Git commands or package installations were performed.


## Final machine checkpoint ? 2026-11-26 21:xx local

- No active NOVEL-IDS Python process remains; Phase C and the API smoke process exited successfully.
- Final machine resources: 6.40 GiB free physical RAM; NVIDIA GPU 0 MiB used / 6001 MiB free / 0% utilization; C: disk 20.87 GB free.
- Google Drive G: is not mounted (`G:\My Drive\CiC-DDos` inaccessible). CIC-DDoS2019 evaluation is blocked by data access, not RAM.
- Final API smoke: PASS on 8 synthetic rows; finite confidence and OOD scores; both frozen residual branches selected by Stage-8 compatibility/distance. All 8 were Unfamiliar on this deliberately unmatched synthetic input; this is a smoke test, not a performance claim.
- Targeted Stage 12 and onboarding tests: 5 passed. Full suite: 180 passed, 3 failed (one pre-existing Stage 5 gradient expectation; two raw-data leakage tests blocked by unavailable G: source files).
- Protected Stage 5/6 source and checkpoint verification: PASS. Phase C results JSON exists with 24 prediction CSVs.
- Remaining to close project: restore G: access and run approved CIC Option A/Option B evaluation; complete validation-parity check (<=1e-5); implement full streaming preprocessing and strict Option B in the inference API; resolve the existing Stage 5 synthetic-gradient test without modifying protected code.
- Project is idle now because all currently accessible authorized work is complete; no process runs between turns.


## 2026-11-26 ? CIC-DDoS2019 missing-file constraint

- User reports five files missing from the CIC-DDoS2019 dataset. This is now an explicit constraint for Phase D. The previous inventory found 13 CSV files (~13.50 GB) under `G:\My Drive\CiC-DDos`; the current machine has no G: drive and no local `data/unseen` folder, so the missing filenames and expected total cannot yet be verified. Do not infer an 18-file expected set or invent filenames.
- Added `docs/CIC_DDOS2019_PARTIAL_DATASET_PLAN.md`. It requires authoritative manifest reconciliation, per-file SHA256/row/label/schema inventory, chunked processing, per-file/per-class sampling under the approved 300k cap, per-file and aggregate metrics, and explicit partial-coverage reporting. No missing file may be synthesized, duplicated, or silently ignored. CIC labels remain evaluation-only; Option A uses only unlabeled target features, Option B only exact feature matches and frozen source stats.
- No CIC evaluation was started because the G: mount is disconnected. No model, source data, labels, splits, or thresholds were changed.


## 2026-11-26 — CIC Drive inventory and streaming sample preparation

- Corrected earlier access diagnosis: G: is mounted and `G:\\My Drive\\CiC-DDos` is accessible in the remote Windows session.
- Recursive inventory: 13 CSV files, 14,492,315,542 bytes, in `01-12` and `03-11`. Metadata inventory artifacts: `C:\\NOVEL_IDS_runs\\phaseD_cic_partial_20261126\\cic_file_inventory.csv` and `cic_inventory_summary.json`.
- Exact reported filenames present: `MSSQL.csv` (03-11) and `Syn.csv` (01-12). Exact names absent: `NetBIOS.csv`, `TFTP.csv`, `UDP.csv`. Related prefixed variants include `DrDoS_NetBIOS.csv`, `DrDoS_UDP.csv`, `DrDoS_MSSQL.csv`; do not treat them as exact replacements absent an authoritative manifest.
- All 13 files share the same 88-column header in header inspection; label column is ` Label`. Preliminary first-10,000-row checks show a filename/content mismatch: `03-11/LDAP.csv` contains raw label `NetBIOS`, and `03-11/MSSQL.csv` contains raw label `LDAP`. Preserve raw row labels; never infer labels from filenames.
- Full-file SHA-256 inventory was attempted but was too slow on the streamed Google Drive mount and produced no output; that process was stopped. Metadata-only inventory is complete; no hashes are claimed.
- Added `scripts/prepare_cic_partial_sample.py`: bounded chunk scan (default 50,000 rows), full per-file row/label/missing/Inf profile, fixed-seed per-file/raw-label reservoir sample, original row index + source filename sidecar, 300,000-row hard cap, no raw-file modification. Bytecode compile and small synthetic code-path smoke test passed; synthetic smoke is not a research result.
- Actual streaming sample job started as PID 12524. Last progress: completed `01-12/DrDoS_DNS.csv` (5,074,413 rows; labels DrDoS_DNS 5,071,011, BENIGN 3,402), completed `01-12/DrDoS_LDAP.csv` (2,181,542 rows; DrDoS_LDAP 2,179,930, BENIGN 1,612), and was scanning `01-12/DrDoS_MSSQL.csv` (2,000,000 rows read at last progress). Sample/profile outputs are written only after the full scan completes. No inference/predictions/metrics yet.
- Next: monitor PID 12524; verify completed sample/profile and resource limits; reconcile full raw-label counts; implement frozen Option A sample-only unlabeled normalization through the existing API; assess Option B exact-match frozen-stat availability; run frozen zero-shot prediction once; calculate per-file and aggregate evaluation-only metrics and coverage limitations. Do not modify weights, thresholds, taxonomy, source partitions, or raw CSVs.


## 2026-11-26 — Phase D sample scan retry (no inference consumed)

- First full sample scan (50,000-row pandas C-engine chunks) failed with `OSError: [Errno 22] Invalid argument` while reading `01-12/DrDoS_NetBIOS.csv` after 2,000,000 rows from that file. It produced no sample CSV, sample manifest, profile JSON, or predictions. This was a data-read failure, not a model result.
- A test of the same file using 10,000-row chunks and the pandas C engine successfully read 2,000,000 rows in 9.4 seconds. A Python-engine label-only check also read 2,000,000 rows successfully, but was slower. No raw file was modified.
- Restarted full sample preparation with the same seed (20261126), same 7,500-per-file/raw-label reservoir cap and 300,000-row hard cap, now using 10,000-row chunks. Active sample job PID 9304. Latest observed progress: `01-12/DrDoS_DNS.csv` at 900,000 rows.
- The failed first inference-wait attempt is archived as `phaseD_auto_inference_attempt1.log`; it stopped before model inference because no sample existed. No CIC predictions or evaluation metrics have been generated. A fresh inference waiter (PID 10376) and metrics waiter (PID 3568) are queued; the latter waits for saved predictions and exits on a recorded stop/failure.
- Do not rerun inference if its output artifacts appear. The inference waiter is configured for one frozen CPU Option A pass, labels excluded, then the metrics waiter calculates evaluation-only metrics from saved predictions and the immutable sample manifest.


## 2026-11-27 ? Finish-today prompt final reconciliation

Source: user message, 2026-11-26 evening (finish-today prompt), plus execution verification on 2026-11-27. This entry supersedes earlier provisional status entries above where they say Phase C had no metrics, CIC evaluation was pending, or the API was incomplete. Historical failed attempts and logs remain preserved unchanged.

### Section 2A ? Phase C recovery ruling
- Used the approved NSL-KDD fine-label family map, including `saint` ? Probe ? `Probe_Recon`; UNSW label normalization and `Backdoors`/`Backdoor` alias; unknown labels remain `UNSUPPORTED_<label>` and are excluded from known-class metrics while counted for OOD.
- Evaluator was hardened and validation/synthetic dry-run checks passed. The final frozen recovery produced per-row predictions before calculating metrics; `results.json` is authoritative and 24 prediction CSVs are preserved under `C:\NOVEL_IDS_runs\phaseC_recovery_20261126`.
- Source-test metrics are reported in the final report and `PROGRESS.md`. `TEST PARTITIONS CLOSED ? 2026-11-26`. No source-test partition was accessed during API completion on 2026-11-27.

### Section 2B ? Backend inference API
- Implemented `load_model`, `onboard_csv`, `predict_csv`, `evaluate_predictions`, and the CLI. CSV profile/onboarding and prediction use bounded chunks; calibration is a deterministic unlabeled sample capped at 50,000 rows; prediction uses bounded batches; CPU fallback is supported.
- `OnboardingReport.config` now contains ordered schema, confidence-bearing feature matches, compatibility and target-only Option A normalization scope/statistics. Prediction summaries include decision counts, taxonomy class counts, thresholds, onboarding/config, model provenance and streaming settings.
- Validation-data input/output example pair is saved under `docs/examples/`; rows are from the NSL-KDD training-derived validation split only, with no labels. GPU source-validation parity passed the 1e-5 probability tolerance.
- Final synthetic end-to-end API stress run passed on 37 rows with renamed/shuffled/extra columns, all-NaN, infinity and unknown categorical values. Predictions with and without a `Label` column were bit-identical; all 37 deliberately unmatched synthetic rows were Unfamiliar (engineering evidence only). Focused API/Stage12 suite: 9 passed.
- The API loader uses source training/validation inputs and source-training OOD references; it does not load test partitions.

### Section 2C ? CIC-DDoS2019
- Partial data evaluation completed on 162,276 sampled rows across 13 available CSVs. Option A used unlabeled target-only calibration; 87/87 features were dataset-specific; strict Option B had zero exact matches and was inapplicable. All decisions were Unfamiliar and accepted coverage was 0%. Missing exact files: `NetBIOS.csv`, `TFTP.csv`, `UDP.csv`. No retraining, fine-tuning or threshold change.

### Section 2D ? Packaging
- README, `requirements.txt`, `docs/INFERENCE_API.md`, `PROGRESS.md`, and final report updated. Requirements were captured with `pip freeze`; no installs. No Git commands.
- Stage 5/6 protected files, weights, losses, architecture, thresholds, splits and preprocessing artifacts were not modified. The last full suite run before the final API contract test addition was 182 passed / 1 failed (protected Stage 5 synthetic gradient expectation); the final focused suite after all edits passed 9/9.


## 2026-11-27 ? Corrective audit of Phase C completeness

The exact finish-today prompt was checked against the frozen artifacts. All 26 freeze-manifest hashes and all 24 recorded Phase C model prediction CSV hashes match. The saved Phase C recovery includes the primary and five ablation variants, plus HGB/MLP metrics; no plain Transformer baseline artifact exists.

The saved Phase C baseline records contain confusion matrices/aggregate metrics but no per-row baseline prediction files with probability/OOD/decision fields. Primary metric objects omit explicit `uncertain_rate` and `accuracy_on_accepted`. The prompt requests six ablation variants in addition to the primary, while only five ablations are present in the frozen manifest/results.

No repair is authorized after the completed one-shot: the only prompt exception allows a metrics-only replay after a metrics-stage crash, and no crash occurred. Do not reopen test data, regenerate baseline predictions, add a test-time ablation, or recompute the missing metrics. These omissions are recorded as final deviations.

Additional API regression tests now cover malformed CSV, missing requested label, mixed non-numeric values, 100k-row chunked onboarding with bounded calibration, and the free-RAM hard stop. Focused API/onboarding/streaming/Stage12 tests: 13 passed. The source-validation parity harness uses `load_model()` and the internal source `batch_forward` helper, not `predict_csv()` on raw source CSV; the separate raw validation example pair is generated through `predict_csv()` but uses the unseen schema path. Preserve this distinction in future reporting.

## 2026-11-27 — Few-hours plan resource hard stop
- Source: user message, 2026-11-27.
- Decision: apply the explicit hard stop because initial preflight measured 1.11 GiB free RAM, below the 2 GiB minimum. Stop all further project work until memory is available.
- Free disk at preflight: 17.46 GiB. No GPU measurement was completed before stopping.
- No project computation, model inference, training, demo sample generation, test-prediction analysis, source/config edits, or protected-file edits were performed in this resumed session. The only intended writes are this decision entry and the progress entry documenting the stop.


## 2026-11-27 — resumed few-hours plan: resource-aware continuation

- Source: user message, 2026-11-27.
- User clarified that if RAM is constrained, continue other feasible steps rather than waiting for RAM recovery. This does not authorize crossing the project's explicit minimum 2 GiB free-RAM guardrail or starting memory-intensive jobs below it.
- Latest live preflight: 2.12 GiB free RAM; 17.22 GiB free disk. RAM is marginally above the hard floor. Proceeded with read-only inspection and documentation reconciliation only; no checkpoint load, training, bulk CSV processing or inference.
- Found docs/STATUS_VERIFIED.md was stale: it reported 25 collection errors / zero tests executed, while later progress and API documentation record a focused suite of 13 passing tests and GPU validation parity. Status file replaced with a dated evidence reconciliation and explicit remaining unknowns.
- Found docs/EVALUATION_REPORT.txt stale relative to the final Phase C counts: it reports 18,418 NSL independent and 61,747 UNSW independent evaluated rows, while final recovery records identify 21,880 and 73,791 source rows. It must not be treated as the final report without an authorized rebuild from saved prediction artifacts.
- Demo pack was absent (only demo_samples/outputs directory existed). No raw source validation CSVs were found in data/raw; only processed validation split joblib artifacts exist. KDD Cup 99 files were not located. No demo samples were fabricated.
- First CIC run remains the only documented CIC inference: 162,276 rows, 87 dataset-specific features, all Unfamiliar. No second run or semantic mapping is claimed.
- No protected Stage 5/6 file, dataset, split, preprocessing artifact, frozen checkpoint, or test partition was changed or reopened.


## 2026-11-27 execution decisions and audit trail

Source for all entries below: user message, 2026-11-27.

- S1: Use only saved Phase C prediction files/results for evaluation reporting. Do not rerun model inference on source test features. Preserve the original source-test result as the headline.
- S2a: Add best_guess_class and best_guess_probability to every row, including Uncertain/Unfamiliar rows; add dataset-level compatibility counts/score and configuration-backed High/Medium/Low trust; keep existing field meanings.
- S2c: Fit one additive per-class bias on calibrated source-validation log-probabilities only, using coordinate ascent over [-2.0, 2.0] in 0.25 increments, three passes, seed 42, and 0.002 squared-bias penalty. Validation gate passed: mean macro-F1 improvement 2.23 percentage points; dataset accuracy changes +0.09 pp NSL-KDD and -0.91 pp UNSW-NB15. Ship the bias in the inference path; retain original test metrics as headline and disclose the post-hoc nature of adjusted test numbers.
- Part D: Use only active validation partitions for NSL-KDD/UNSW-NB15, user-supplied KDD Cup 99 10% data if present, and CIC files already on the laptop. KDD Cup 99 source file was not supplied; do not replace it. Keep raw column names/values and separate labels from inference inputs.
- S3 mapping: Create CIC feature metadata and mapping before prediction. Mapping is documentation/descriptor-based and uses no CIC labels or performance. Level 1 only for flow duration, protocol, forward bytes and backward bytes; Level 2 is group_only; Level 3 remains dataset-specific. Mapping SHA-256 is recorded in PROGRESS.md before the second-run inference.
- S3 Option A: headline uses unlabeled target per-dataset median/IQR normalization (previously approved Option A). S3 Option B: strict comparison uses equal-dataset-mean source-training medians/IQRs for Level-1 numeric features only; other numeric features continue using unlabeled target statistics. No retraining, fine-tuning, threshold changes, or label use for mapping.
- S3 sample: use at most 150,000 rows from the locally available CIC aggregate, per-class cap 15,000, seed 42; keep labels in a separate evaluation-only file. Original per-row source-file identity was not preserved in the aggregate, so per-attack-file rates must be marked unavailable.
- S4: skip today. Also defer the unseen-dataset selection prompt and few-shot adaptation. Record as future work, not done.
- Protected scope: no Stage 5 source file, Stage 5/6 checkpoint, dataset, split, preprocessing artifact, or raw data was modified. No training or source-test inference was performed.


## 2026-11-27 - mandatory frozen-artifact integrity stop
- Source: user message, 2026-11-27; NOVEL-IDS few-hours plan Section 4.
- During the live S0 validation audit, `phasec.verify_manifest()` computed SHA-256 `7bd0200411bfe1d680e2b2e558163a4dc7dd520315062a6c91db4985fc3c8a4c` for the frozen `phaseC_evaluator_script` entry and it did not match the hash recorded in `freeze_manifest.json`.
- This is an explicit hard stop. No further model loading, evaluation, inference, training, source/config changes, or CIC retries are permitted until the project owner reconciles the frozen evaluator file and manifest outside this run. No attempt was made to overwrite the manifest, recalculate an accepted baseline, or bypass the check.
- The S0 script exited before loading the primary checkpoint or executing a validation batch. The report must not claim a live S0 runtime audit.


## 2026-11-27 — continuation scope clarification after Phase C integrity stop

- The frozen `phaseC_evaluator_script` mismatch blocks executing the Phase C evaluator and workflows that load the model through the current inference loader (which imports `run_phaseC_one_shot.py`). The manifest must not be rewritten or bypassed.
- The mismatch does not prohibit the user's explicitly ordered saved-prediction-only S1 report, read-only demo artifact verification, synthetic API tests that do not load a checkpoint, or documentation/packaging. Those independent tasks were continued.
- S1 report and figures were rebuilt from saved Phase C prediction CSVs and `results.json` only. No test feature rows were reopened and no model inference was run. Original pre-registered metrics remain the headline.
- The class-prior post-hoc comparison was computed from existing original/adjusted prediction CSVs only. It is disclosed as post-hoc; it does not replace the original headline.
- The six demo CSV hashes and row counts match the sample manifest. All six existing generic unseen-route summaries report 500 Unfamiliar, compatibility 0.0, Low trust. Documentation now states this rather than implying source-schema compatibility.
- Focused API/onboarding/streaming/Stage-12 synthetic tests passed 13/13 in 7.21 seconds without calling `load_model()`.
- CIC mapping files and hashes were verified read-only. No second CIC inference was run because the current API loader would import the mismatched Phase C evaluator module.


## 2026-11-27 — authoritative recovery-manifest reconciliation and final audit

- The original one-shot manifest predates the approved Phase C recovery amendment. Its `phaseC_evaluator_script` mismatch against the amended current script is expected and is not the active integrity failure.
- The completed recovery `results.json` references `C:\NOVEL_IDS_runs\phaseC_recovery_20261126\freeze_manifest.json`; its manifest SHA-256 `aab8674579ee39cbc54e9816ace0c76429413260102b4f4d33cfc6d3dd23c201` matches the value recorded in `results.json`.
- A read-only check of all 26 recovery manifest entries found 25 matches and one genuine mismatch: `phaseC_recovery_evaluator` (`scripts/phaseC_recovery_execute.py`), recorded SHA-256 `a63b65debd48127e94825f5d51e205f877de33219dd6338f907be7ba231c8cb2`, current SHA-256 `5b20ab90ee76f3872e65fc0fc9e76402f8abc55719da9d0eae6f2f363d2ecd3d`.
- The earlier S0 verifier calls `run_phaseC_one_shot.verify_manifest()` with the default original-manifest path; its first failure was therefore against the superseded manifest. The recovery-manifest audit then found the genuine recovery evaluator mismatch. No model was loaded after this audit and no manifest was modified.
- Final focused synthetic API/onboarding/streaming/Stage-12 tests rerun: 13 passed in 41.93s. Python compilation of inference API, CLI and `app.py` passed. These checks did not load the checkpoint.
- S1 report was supplemented with saved macro ROC-AUC/PR-AUC, HGB and MLP aggregate comparisons, and explicit independent-view risk-coverage values. All were extracted from frozen saved result/prediction artifacts; no inference or test feature reopening.
- Plan remains incomplete only where explicitly blocked/skipped: S0 runtime checkpoint audit and S3 mapping-conditioned Option A/Option B second-run inference/evaluation. S4 remains intentionally skipped. Do not bypass the active frozen recovery-evaluator mismatch.


## 2026-11-27 evening — owner-authorized integrity ruling, source-format correction and CIC run

Source: user message, 2026-11-27 evening.

### Section 1 — Phase C evaluator integrity ruling

- Do not edit either freeze manifest and do not rewrite the evaluator to match its recorded hash.
- The recovery manifest is authoritative. Its recorded SHA matches the value in results.json. The 25/26 audit matches every saved result/model entry except phaseC_recovery_evaluator.
- Recorded evaluator SHA: a63b65debd48127e94825f5d51e205f877de33219dd6338f907be7ba231c8cb2. Current SHA: 5b20ab90ee76f3872e65fc0fc9e76402f8abc55719da9d0eae6f2f363d2ecd3d.
- No exact-hash original copy was found in the recovery directory/project scripts. The original version is not recovered; no diff or hunk classification is possible. Current script mtime is later than results.json. Saved results and 24 prediction CSVs remain hash-verified; exact current-script replay is not guaranteed.
- Apply the owner ruling: the evaluator is complete and no longer a protected file for execution. S0 validation-only audit and CIC inference do not execute the recovery evaluator. No source-test inference was rerun.

### Section 2 — source-format demos

- The raw NSL-KDD and UNSW-NB15 samples already contain original source names and raw values; the generator selected raw validation rows. No regeneration, superseded folder, or sample-manifest replacement was necessary.
- Exact normalized schema fingerprints identify NSL-KDD 41/41 and UNSW-NB15 42/42. The route excludes label and dataset metadata columns, applies documented aliases, and uses the stored source-training-fitted preprocessors. Both schemas return compatibility 1.0 / High trust.
- The previous zero-compatibility outputs were produced by the generic unseen-schema route before source recognition was reflected in demo output generation.
- Source raw API predictions match saved Phase-E validation probabilities after applying the existing additive class-prior bias in log-probability space: max abs difference 2.47e-7 NSL and 5.73e-7 UNSW (limit 1e-5). Labeled/unlabeled prediction outputs are identical.
- Labeled 500-row demo metrics: NSL accuracy/macro-F1 1.000/1.000; UNSW 0.792/0.5907. Explicitly demo-only, not test results.
- CIC demo pair remains unknown schema, compatibility 0.465116 / Medium, all 500 Unfamiliar.
- An additive unseen-schema numeric conversion was necessary for CIC metadata-driven normalization: declared numeric/continuous/integer/binary columns are coerced in both calibration and prediction frames. Invalid tokens become masked missing values. This does not alter frozen model/preprocessing artifacts. Added a regression test.

### Section 3 — CIC second run

- Earlier 137,312-row attempt stopped at 73,728 rows with 3.06 GiB free RAM and no recorded inference error; PROGRESS.md records the earlier conservative integrity gate as the stop. Mapping SHA matched the pre-inference record.
- Rechecked mapping SHA 6cccab77a7892d469731955a519405a6eb1d4b370a3cacfbc7aa6a31f957eb59, prepared feature/label hashes, seed 42, 137,312 rows, 86 columns and 15,000 per-label cap. Disk free was 16.88 GiB; full sample retained.
- Option A completed. Compatibility 0.465116 (4 exact, 72 group-only, 10 dataset-specific), Medium trust, 137,312 Unfamiliar decisions, zero accepted coverage. Forced best-guess attack-vs-normal accuracy 0.568377, precision 0.974329, recall 0.529392, F1 0.686034. 1-P(Normal) AUROC/AUPR 0.771223/0.966248 (“useful signal”); OOD AUROC/AUPR 0.589223/0.870222 (“no usable signal”). Per-label rates and Normal/DoS matrix are in docs/EVALUATION_REPORT.md and the CIC run report.
- Option B stopped at the API hard guard when free RAM fell below 2 GiB. No Option B predictions/metrics and no retry. First 162,276-row CIC run preserved.
- No training, fine-tuning, threshold changes, or source-test access.

### Section 4 — S0, documentation and permanent deviations

- S0 runtime audit completed on 64 raw NSL-KDD validation rows only; Stage 5–11 tensors finite. Inventory, trainability, G/C stats, tensor shapes and ranks saved to docs/pipeline_truth_check.json. No test partition loaded.
- Updated STATUS_VERIFIED.md, EVALUATION_REPORT.md, FINAL_REPORT_2026-11-26.md, INFERENCE_API.md, README_DEMO_SAMPLES.md and PROGRESS.md; created PHASEC_INTEGRITY_NOTE.md.
- Focused suite: 18 passed before numeric coercion regression; 21 passed in 9.73s after.
- Permanent deviations: missing sixth ablation; baseline per-row artifacts absent; no plain Transformer test numbers; evaluator original unrecovered; CIC Option B incomplete; Stage 6 qualification unchanged; CIC source-file identity unavailable; KDD Cup 99 not supplied; S4 remains skipped.
- Stage 6 qualification: original pre-registered criterion result NO_QUALIFYING_STAGE6_ARM. Candidate 09 / lambda_decorr=1.0 uses a revised criterion applied after results were seen on logical grounds. Residual contains measurable detection information beyond random features, but learned encoder does not exceed random projection of E_d; original rank gate fails; L_decorr effect is not distinguishable from noise on one seed.
- No Stage 5 file, snapshot, checkpoint, dataset, labels, splits, fitted preprocessing artifact, taxonomy, calibration or thresholds changed. No Git or installs.


## 2026-11-27 — Option B CIC continuation result

User instruction: “check ram and continue the pending work fast.” Fresh preflight: 3.81 GiB free RAM and 21.94 GiB free C: disk. The previous Option B RAM failure was addressed by a single resource-conscious retry with batch size 32 and chunk size 2,048; the same frozen model, 137,312-row seed-42 feature sample, mapping, metadata, and normalization mode were used. The API 2 GiB guard stayed active. Option B completed, ending at 2.681 GiB free RAM. No labels were read until predictions were saved. No training, fine-tuning, threshold change, test partition access, or protected-file change. Result: all rows Unfamiliar (0% accepted coverage); forced diagnostics are not accepted operational metrics. Combined metrics and hashes are in the CIC second-run report.


## 2026-11-27 ? Dashboard operational verification completed

- Streamlit 1.67.0 was already present in the project virtual environment; no package installation was performed.
- Streamlit AppTest loaded the approved frozen checkpoint on CPU and reported ?Frozen model loaded and verified?; checkpoint, Stage 5 and Stage 6 hashes matched the loaded model info.
- The dashboard uploaded docs/examples/inference_validation_input.csv (12 raw NSL-KDD validation feature rows; no labels), completed inference for 12 rows, and produced finite numeric outputs with no app exceptions.
- Exact source schema recognized as NSL-KDD: 41 available features, compatibility 1.0, trust High. Decisions: 7 Known attack, 4 Normal, 1 Unfamiliar. This is an engineering smoke test on validation data, not a new research metric.
- Prediction CSV and summary JSON serialized successfully (3,393 and 41,623 bytes); both corresponding download controls are wired in app.py.
- Headless Streamlit server returned HTTP 200 for /_stcore/health and /; the test server was stopped after verification.
- No training, fine-tuning, threshold change, package install, source-test access, or protected artifact modification.


## 2026-12-13 — Step 2 Stage 5B experiment design approval and implementation boundary

User approved beginning Step 2 after Step 1 was closed. The experiment is isolated under novel_ids_experimental/representation and compares four configurations: shared-only, existing shared-context adapter, independent dataset-specific adapters, and combined shared-context plus dataset-specific residual adapters. Five paired seeds (42–46) are planned. All model selection uses the active v2 train/validation splits only; independent test partitions remain closed.

The experimental trainer uses the train/validation-only artifacts with manifest and SHA-256 verification. It reuses the existing Stage 5 objective, per-dataset heads and reconstruction decoders. Per-run validation reporting includes accuracy, macro precision/recall/F1, weighted F1 and per-class precision/recall/F1/support. Paired initializations are controlled by resetting the downstream head/decoder initialization and training augmentation RNG streams per seed across configurations.

Safety: original src/novel_ids code, accepted Stage 5/6 checkpoints, datasets, split artifacts, predictions and manifests remain unchanged. Runtime resource floors: >=2 GiB free RAM, >=10 GiB free disk, and CUDA allocation <6 GiB. Latest observed free RAM was about 2.96 GiB, so training must wait until preflight and live resource checks pass.

Current status is implementation/preflight only. A synthetic CPU preflight was corrected after its first test assertion incorrectly expected gradients for an inactive dataset branch. The next preflight launch is awaiting the user's Run action in the ChatGPT/Desktop Commander confirmation UI. No Stage 5B training or architecture selection result exists yet.


## 2026-12-13 — Step 2 preflights passed; paired training launched

- Fresh compileall passed for novel_ids_experimental/representation; the runner plan-only check confirmed 4 configurations × 5 seeds = 20 runs, 10,000-step cap and 500-step validation interval.
- Synthetic CPU preflight passed for all four adapter modes, including finite outputs, backward propagation and both dataset-specific adapter gradient branches.
- Real train/validation-only loader preflight passed. NSL-KDD loaded 100,778 train / 25,074 validation rows (23 native labels); UNSW-NB15 loaded 140,273 train / 32,999 validation rows (10 native labels). Each input tensor family has 78 feature positions. Both dataset classifier heads and reconstruction decoders initialized. The manifest certified train/validation-only access; independent test partitions were not loaded.
- One actual optimizer-update smoke test passed on the dataset_specific variant with finite classification/reconstruction losses for both datasets. No test partitions were accessed.
- Full sequential 20-run comparison launched with CUDA, batch/sub-batch size 256, max 10,000 steps/run and validation every 500 steps. Progress/checkpoints are under C:\\NOVEL_IDS_runs\\step2_representation; current process PID 20156.
- Latest observed run: shared_only / seed 42 reached global step 1,000; best validation mean dataset macro-F1 0.3738215 (NSL-KDD 0.3927773; UNSW-NB15 0.3548657). This is an early validation checkpoint, not a final comparison or independent-test result.
- Latest observed resources during training: approximately 3.6 GiB free RAM, 16.06 GiB free disk, 5,673 MiB free GPU memory, GPU temperature 55 C. The hard stop remains <2 GiB free RAM, <10 GiB free disk or CUDA allocation >=6 GiB.
- Original src/novel_ids code, accepted checkpoints, source datasets, split artifacts, prediction files and manifests remain untouched. No winning adapter or scientific improvement has been declared.


## 2026-12-13 — Step 2 training progress check

- Resumed monitoring of the existing sequential experiment process (PID 20156); it remains active. No duplicate runner was started.
- shared_only / seed 42 has advanced to global step 3,000 of 10,000; six validation evaluations completed; no degradation stop streak. Best validation mean dataset macro-F1 is 0.4802762 (NSL-KDD 0.5461500; UNSW-NB15 0.4144024), checkpoint step 3,000.
- Latest resource check: 4.65 GiB free RAM, 15.49 GiB free C: disk, 5,673 MiB free GPU memory, GPU temperature 55 C. Process memory approximately 0.82 GiB at last process inspection.
- Run remains validation-only; no independent-test data accessed and no final comparison/selection is available yet. Original source code/checkpoints/data/splits/predictions remain untouched.


## Step 2 continuation check — 2026-12-13
- The original sequential runner (launcher PID 20156; Python training child PID 33336) remains active; no duplicate runner was started.
- Current run remains `shared_only`, seed 42. Latest saved best checkpoint is still global step 3,000/10,000, validation mean macro-F1 0.480276; NSL-KDD 0.546150 and UNSW-NB15 0.414402. This is a validation-only interim checkpoint, not a final result.
- Training child CPU time increased from 843.7 s to 979.7 s between checks, confirming active computation despite no newer best-checkpoint metadata.
- Latest resource snapshot: free RAM 5.01 GiB; free C: disk 16.17 GiB; GPU used 329 MiB / free 5,673 MiB, utilization 35%, temperature 53 C. All hard resource limits remain satisfied.
- The runner remains configured for 4 adapter modes × 5 seeds (20 sequential runs), 10,000-step cap/run, 500-step validation, train/validation-only selection. Independent test partitions remain untouched. Continue monitoring the same process; do not restart or change the plan unless a hard stop or verified failure occurs.


## 2026-12-13 — Revised Step 2: cancel adapter grid; evaluate one Stage 10 tokenizer improvement

**Source:** User message, 2026-12-13 (project-owner pre-approval).

1. Cancel the 20-run Stage 5B adapter grid. Configurations 3 and 4 use per-dataset adapter branches that cannot serve an unseen dataset under the approved zero-shot design. The owner reports a small dataset-specific branch probe contribution (approximately +0.017 mean macro-F1); this is recorded as owner-supplied rationale unless independently recalculated from the saved probe artifacts. The 20-run grid is not needed.
2. Retain the existing Shared-Context Adapter as the approved Stage 5 design. Keep `novel_ids_experimental/` and all generated grid outputs as a historical record. Do not modify original Stage 5 source files, Stage 5 snapshot, or accepted checkpoints. Delete nothing.
3. Stop evidence is recorded at `C:\NOVEL_IDS_runs\step2_adapter_grid\STOPPED_STATUS.md`. Seed 42 completed; seed 43 was stopped with its best saved checkpoint at step 7,000. The worker's exact in-memory step and terminal log tail were not persisted. No remaining grid worker was found after termination.
4. The only proposed improvement for revised Step 2 is Stage 10 piecewise-linear numeric tokenization (PLE), with variant A existing tokenizer, B PLE replacement for numeric value contribution, and C PLE added to existing Stage 5 token embeddings. No new stage is introduced. Stage 5 protected files and Stage 5/6 checkpoints remain unchanged.
5. Validation-only acceptance gate: three-seed mean validation mean macro-F1 must exceed variant A by at least 1.5 percentage points; neither dataset's validation macro-F1 may drop by more than 2 points; validation accuracy may not drop on either dataset. Otherwise retain baseline tokenizer A and stop. Maximum four new runs, each capped at 40 minutes.
6. Independent test evaluation is conditionally authorized only after acceptance, after recording configuration/checkpoint hashes in `PROGRESS.md`, and must include the explicit post-hoc disclosure from the owner message. Do not tune against test data. If any multiclass independent-test metric exceeds 95%, stop and perform a leakage audit before reporting.
7. No independent test features are to be accessed during implementation, tokenizer-edge fitting, training, selection, calibration, or OOD threshold fitting. Numeric quantile edges are fitted from source training rows only; target-unseen edges, if applicable, use only unlabeled target data under approved Option A.
8. Technical implementation review found that Stage 10 currently receives only Stage 5 token embeddings, fused `Z_u`, and `M_avail`; raw numeric values and feature identities are constructed upstream by Stage 5. A PLE-only Stage 10 path can be added without editing Stage 5 only if the training and inference callers pass the required raw numeric/identity inputs and preserve the categorical, group, and missingness components. This integration must be tested before training.
9. **Clarification required before training:** the owner message says “Stage 5 to 9 stay frozen/unchanged” while also requiring the same nonzero CORAL coefficient (0.05). If Stage 7–9 weights are frozen, CORAL has no trainable path and cannot contribute gradients; if Stage 7–9 remain trainable, they are not frozen. Do not launch training until the intended meaning is confirmed. This is an implementation ambiguity, not a hash or resource hard stop.
10. Baseline validation figures in the owner message were located in `C:\NOVEL_IDS_runs\phaseA_primary_seed43_final_retry2\phaseA_calibration.json`; independent test figures were found in the saved Phase C metrics JSON. The primary checkpoint SHA256 and Stage 5 snapshot SHA256 match the recorded values. Full protected-file manifest comparison remains part of the pre-run gate.


## 2026-12-13 — Stage 10 PLE training-semantics clarification

Source: User selected Option 2 in conversation, 2026-12-13.

- Keep Stage 5 and Stage 6 frozen.
- Preserve the existing training behavior: Stage 7 gate and Stage 8 W_a/W_u projections trainable; Stage 8 CORAL lambda 0.05 remains active and contributes to the loss.
- Stage 9 remains the existing parameter-free fusion operation (there are no Stage 9 weights to optimize).
- Stage 10 Transformer plus the new PLE projection/FiLM parameters trainable; Stage 11 classifier trainable.
- Do not change the approved class-weighted cross-entropy, Stage 8 alignment/CORAL objective, optimizer, batch sizing, source splits or taxonomy.
- This resolves the earlier freeze/CORAL ambiguity for the revised Stage 10 PLE experiment. It does not authorize changes to Stage 5/6.

## 2026-12-13 - Stage 10 PLE C seed42 recovery attempt and RAM hard stop

- The previously interrupted step2_ple_C_seed42_full run was preserved unchanged. No active training process existed before recovery.
- First detached-launch attempt used a pre-created run directory and was correctly rejected by the runner's overwrite guard; its launcher/error logs are retained under C:\NOVEL_IDS_runs\step2_ple_C_seed42_recovery01 and C:\NOVEL_IDS_runs\step2_ple_C_seed42_recovery01_logs.
- Corrected detached launch used a runner-owned fresh output directory C:\NOVEL_IDS_runs\step2_ple_C_seed42_recovery02, with stdout/stderr captured under C:\NOVEL_IDS_runs\step2_ple_C_seed42_recovery02_logs. This confirmed durable error logging.
- Seed42 PLE C used the unchanged approved configuration: batch 256 per dataset, 20,000-step cap, validation every 500, CORAL lambda 0.05, Stage 5/6 frozen, Stage 7/8/10/11 trainable. PLE edges fitted from 241,051 training rows only; edge SHA-256 8e50716feea8d902bf0e178246ab52b768a0182ada056227cb3520d22c5a22ad.
- Reference fitting completed, then the runner logged optimizer step 1. The hard RAM guard stopped at step 2: free RAM was 1.93 GiB (<2 GiB). Exact traceback is retained in step2_ple_C_seed42_recovery02_logs\error.log. This is a confirmed RAM hard stop, not a CUDA OOM. No best/last checkpoint or result JSON was created.
- No experiment hyperparameters, batch size, model source, Stage 5/6 files, or prior results were changed. All partial run folders and logs were preserved; nothing was deleted. Independent test partitions remain unopened.
- Do not retry the same batch-256 configuration until additional system RAM is available at launch (e.g. after a clean restart and closing nonessential applications). Do not silently reduce batch size because that changes comparability with B43/C43; any such change needs a separately documented experimental protocol. Do not start seed44 until seed42 completes and the validation acceptance gate is evaluated.


## 2026-12-13 — Stage 10 PLE recovery runner and detached-launch hardening

- Preserved the interrupted C seed42 recovery05 run and all its checkpoints/logs unchanged. Its best checkpoint is step 500 (validation mean macro-F1 0.6952694); its latest training checkpoint is step 536. The checkpoint predates the addition of RNG, row-sampler and cursor state, so it is not an exact-resume checkpoint. Do not treat it as a completed experiment or resume it as if the stochastic sequence were reproducible.
- Confirmed recovery05 stopped at step 541 after one validation, with forrtl error (200): program aborting due to window-CLOSE event. At last logged step, free RAM was 3.97 GiB and GPU allocation 552.3 MiB; this is not the configured RAM hard stop or a CUDA OOM. The precise origin of the close event is not proven.
- Created a duplicate runner at novel_ids_experimental/stage10_ple/run_stage10_ple_experiment_recovery.py; the original runner remains unchanged. The recovery runner saves/restores Python, NumPy, CPU/CUDA Torch, batch-generator and per-dataset sampler RNG state; permutations/cursors; model, optimizer and scaler; validation history and early-stop state. Resume validates Stage5/6/taxonomy hashes and critical run configuration before restoring.
- Recovery runner passed Python compilation and --help. A checkpoint serialization/restoration round-trip test passed, restoring next step 537, both data cursors, validation history and best metric. This tests state round-tripping, not a complete mid-training resume of the full model.
- Created C:\NOVEL_IDS_runs\launch_ple_detached.py, which launches the runner in a DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, with stdout/stderr redirected to persistent logs and PID recorded. A detached-child test survived launcher exit, completed its 8-second run, and wrote both START/FINISH records to the redirected log.
- No protected Stage5/6 files/checkpoints, model architecture, loss, optimizer, batch size, split, taxonomy or test-data handling were changed. No existing files or partial runs were deleted. The recovery05 partial checkpoints remain preserved.
- Next authorized action: start a fresh, same-configuration C seed42 run in a new unique output directory using the hardened launcher. Do not claim the old recovery05 checkpoint is an exact continuation. Keep seed44 pending the pre-registered validation acceptance gate.


## 2026-12-13 — Stage 10 PLE C seed42 recovery06 completed

- Hardened detached run completed normally at step 8,500 after the configured six non-improving validation checks (after the minimum eight validations). No window-close error occurred.
- Best checkpoint: step 5,500; validation mean macro-F1 75.165659%; NSL-KDD macro-F1 91.554624%, accuracy 99.796602%; UNSW-NB15 macro-F1 58.776695%, accuracy 80.893360%.
- Compared with saved A seed42 validation: mean macro-F1 improved from 72.9957% to 75.1657% (+2.1700 pp); NSL-KDD macro-F1 +0.1129 pp and accuracy +0.0678 pp; UNSW-NB15 macro-F1 +4.2269 pp and accuracy +0.6093 pp. Seed42 meets the per-seed direction of the pre-registered gate.
- Run result: 8,500 steps, 1,501.14 seconds, peak GPU allocation 552.3 MiB. Best checkpoint SHA256 0f5db4071774a4d5332d1bf2fb9342284afdf4a88cf0499bb0b46cb2010a3504; last checkpoint SHA256 2171fd5a77908f5ebb65e2ae36c8bea69453ba7c006bf80643a6a4523f025ff1.
- Final resource check: 6.57 GiB free RAM, 15.31 GiB free C: disk, 0 MiB GPU used; training PID exited. No independent test partition was opened.
- Combined with C seed43, the two-seed mean validation macro-F1 gain over matching A seeds is approximately +2.19 percentage points. The approved C seed44 run remains necessary for the three-seed acceptance decision. Proceed with C seed44 only; do not run independent test evaluation yet.


## 2026-12-13 — Stage 10 PLE three-seed validation acceptance gate PASSED

- Final C seed44 completed normally at step 7,500 after six non-improving validations. Best checkpoint step 4,500: mean macro-F1 73.891258%; NSL-KDD macro-F1 94.089627%, accuracy 99.728803%; UNSW-NB15 macro-F1 53.692890%, accuracy 80.647898%. Best SHA256: 2c4d0a59b5efeaa1044e288f7bd6480b8a5961863009249038872d6a1b1da64d.
- Matching A vs C three-seed validation averages:
  - Mean of dataset macro-F1: A 73.3636%, C 75.0279%, gain +1.6644 percentage points (required >=1.5 pp).
  - NSL-KDD macro-F1: A 92.0402%, C 92.7868%, gain +0.7466 pp (no >2 pp drop).
  - UNSW-NB15 macro-F1: A 54.6869%, C 57.2690%, gain +2.5821 pp (no >2 pp drop).
  - NSL-KDD accuracy: A 99.6730%, C 99.7315%, gain +0.0585 pp.
  - UNSW-NB15 accuracy: A 79.8661%, C 80.5944%, gain +0.7283 pp.
- All per-seed validation accuracy comparisons also pass: C42, C43 and C44 each exceed their matching A seed's accuracy on both datasets. Therefore all pre-registered validation acceptance conditions pass.
- C42 best: step5500, mean 75.165659%, SHA256 0f5db4071774a4d5332d1bf2fb9342284afdf4a88cf0499bb0b46cb2010a3504. C43 best: step5000, mean 76.026861%, SHA256 65d86592ccdc7967bf71dad62b5f5f25834b40e12fdc601a6ab9a4b9cf090991. C44 best: step4500, mean 73.891258%, SHA256 2c4d0a59b5efeaa1044e288f7bd6480b8a5961863009249038872d6a1b1da64d.
- Select C seed43 best checkpoint for the single final calibration/test path because it has the highest validation mean macro-F1 among the three C seeds. This selection is validation-only; no test partition has been opened. Do not ensemble seeds or tune based on test.
- The full acceptance gate is passed. Next: record selected checkpoint/config/PLE-edge/taxonomy hashes, fit temperature and OOD references/thresholds using validation and training partitions only, then perform the conditionally authorized one-shot independent test evaluation with the mandatory post-hoc disclosure. No test access before hash record and calibration artifacts are complete.


## 2026-12-13 — One-shot PLE C independent test completed; do not promote over primary

- Completed one independent-test evaluation using only test_independent: NSL-KDD 21,880 rows and UNSW-NB15 73,791 rows (pooled 95,671). test_full was not evaluated. No test tuning or rerun occurred.
- Selected C seed43 checkpoint SHA256 65d86592ccdc7967bf71dad62b5f5f25834b40e12fdc601a6ab9a4b9cf090991; calibration SHA256 6eab358dda1eb85ae09b05b6d5bb1cb17cf1ed6086259f9ab162d1b515f9596c; frozen config SHA256 ef41dc83708a5b9b9c8dd9e02b65ba6f306a8d9c2a2bdfb126359d4f5beea799.
- Pooled independent test: accuracy 76.6523%, macro-F1 45.0831%, weighted-F1 77.1859%. Original pre-registered primary result: accuracy 76.81%, macro-F1 47.67%, weighted-F1 77.68%. PLE differences: -0.16 pp accuracy, -2.59 pp macro-F1, -0.49 pp weighted-F1. PLE C did not improve on the primary model on these pooled test metrics.
- Per-dataset multiclass results (macro-F1 averaged only over classes with nonzero true support): NSL-KDD accuracy 77.30%, macro-F1 57.58%, weighted-F1 73.01%; UNSW-NB15 accuracy 76.46%, macro-F1 46.39%, weighted-F1 79.22%. Full 12-class per-class metrics and confusion matrices retained in results.json.
- Native results: NSL 5-family accuracy 77.30%, macro-F1 57.58%; UNSW 10-class accuracy 76.46%, macro-F1 46.39%.
- Pooled binary attack-vs-normal: accuracy 84.90%, precision 83.14%, recall 89.58%, F1 86.24%, specificity 79.66%, FAR 20.34%. NSL binary F1 78.03%; UNSW binary F1 88.24%.
- Selective evaluation: frozen p10 confidence threshold produced 84.40% test coverage and 83.04% selective accuracy. The validation-selected 90%-accuracy operating point (93.08% validation coverage, 90.01% validation selective accuracy) produced 90.01% test coverage but only 79.29% test selective accuracy. Validation selective performance did not generalize to test.
- Pooled OOD test-only proxy: AUROC 80.52%, average precision 28.95%, FPR@95TPR 60.16%, with 3,715 positive NSL test-only attacks. NSL-only AUROC 87.68%; UNSW had no positives under this proxy, so its ranking metrics are undefined. This is not a strict leave-one-family-out benchmark.
- ECE: NSL-KDD 20.53%, UNSW-NB15 6.59%. Pooled risk-coverage table and all class-level metrics are in results.json.
- Result JSON SHA256 after supported-class macro-average correction: B9B1D1530FEABD4C9DBFA9D8F48D8332381CD1A6608E308BA036ED37239D04A1. NSL prediction CSV SHA256 56AFA9D410E353797A06822BE95D5B126703EA1CE91287772F86AE0113D3AA83; UNSW prediction CSV SHA256 06D133D8900E05D1B72E7AA7259F185BFAB25D0BA9E331BFE2E08E27B52D4DC1.
- Mandatory disclosure recorded in results.json and docs/STEP2_PLE_FINAL_REPORT.md: this model was developed after the primary model's test results were seen; its test numbers are not an unbiased estimate.
- Decision: retain the original primary model as the default reference; do not promote PLE C based on this post-hoc test. Do not tune PLE against these test results. Keep PLE C as an experimental candidate pending a future pre-registered unseen-data evaluation.
- The standard inference API does not yet load the PLE checkpoint. This experiment used the dedicated experimental PLE inference path. No protected Stage5/6 files or original runner were changed.
- Test process exited normally. Final resource check: 5.79 GiB free RAM, 10.77 GiB free C: disk, GPU idle.


## 2026-12-13 — Step 2 closure and production inference lock

- Decision: do not promote PLE C. Its pooled one-shot independent-test accuracy/macro-F1/weighted-F1 (76.65/45.08/77.19%) were below the original primary (76.81/47.67/77.68%). The mandatory post-hoc disclosure remains in docs/STEP2_PLE_FINAL_REPORT.md.
- Preserve PLE C checkpoints and research artifacts in C:\NOVEL_IDS_runs\step2_ple_C_seed43_full and associated experiment directories. No cleanup/deletion.
- Keep app.py default checkpoint at C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed43; retain explicit NOVEL_IDS_CHECKPOINT environment override.
- Actual public CUDA load_model() smoke test passed. Loaded primary SHA matches the API's frozen PRIMARY_SHA; Stage5/Stage6 hashes match.
- Focused regression suite covering inference onboarding/source schemas/streaming and Stage10–12: 43 passed. This does not represent a full repository test-suite pass; the prior full-suite report of 182 passed/1 protected Stage5 synthetic fixture failure remains.
- No changes to production inference code, app code, protected Stage5/6, primary checkpoint, calibration, or thresholds. PLE C remains separate and is not exposed as a selectable dashboard model.

## 2026-12-13 — dashboard disk-backed result storage decision

- Decision: keep the public predict_csv default return type unchanged for compatibility; add an explicit disk_backed=True mode for the Streamlit application.
- Decision: use SQLite as the persisted prediction store so dashboard filtering, sorting and pagination can be performed in SQL without materializing the full prediction table in RAM.
- Decision: compute decision/category/confidence summaries from the SQLite result store and preserve the existing Stage 12 outputs, calibrated confidence and OOD values. The UI review slider remains display-only.
- Decision: preserve existing history semantics (session-local latest 20 analyses), but retain only result-store references in session state. Store databases persist under C:\NOVEL_IDS_runs\dashboard_results; no automatic cleanup is performed to avoid deleting user artifacts.
- Safety: disk-backed output checks free space on the C: volume used by C:\NOVEL_IDS_runs and stops below 10 GiB. Existing inference RAM hard stop below 2 GiB remains active.
- Evidence: 44 focused inference/Stage10–12 tests passed; 9 streaming/onboarding tests passed; direct 12-row disk-backed frozen-model inference preserved decision counts; AppTest Results and export passed with zero exceptions; actual upload-to-SQLite app flow passed with zero exceptions.
- Not established: 1 GiB throughput/capacity, multi-session concurrency, persistent-history recovery after Streamlit restart, or Streamlit's peak memory while delivering a large download. Do not claim these are verified.
- Model selection and research metrics are unaffected. Original Stage7–11 primary remains default; Stage5/6 and their checkpoints remain protected.


## 2026-12-13 — Stage 5B baseline completion vs cancelled Step 2 grid

- Verified source: the accepted baseline's Stage 5B shared-context adapter is implemented in dual_encoder.py; D_5B is implemented in reconstruction_decoder.py and used by stage5_training.py to train and validate reconstruction heads.
- Verified artifacts: Stage 5 snapshot and accepted Stage 6 checkpoint exist and their SHA-256 values match the recorded frozen values. The production Stage 7–11 primary checkpoint SHA also matches.
- Clarification: the separate Step 2 four-adapter-mode, five-seed (20-run) Stage 5B comparison was cancelled by the project owner. It is not a prerequisite for the accepted baseline; seed42 completed and seed43 was stopped at its best saved step 7,000 checkpoint. Remaining planned runs were not completed and no winner was selected.
- The cancelled experiment remains archived and must not be resumed. The original Shared-Context Adapter remains the approved baseline.
- No Stage 5/6 source or checkpoint was changed during the dashboard result-store implementation.


## 2026-12-13 — controlled 100,000-row disk-backed benchmark decision

- Decision: use a 100,000-row synthetic repeated-fixture run as an engineering throughput check only; do not treat it as a research metric or representative traffic benchmark.
- Observed: 12.58 MiB input; onboarding 9.99 s; inference + SQLite store 23.59 s; total 33.58 s; 4,238.5 rows/s; database 26.71 MiB; 100-row page retrieval and 100,000-row summary reconciliation passed.
- Resource evidence: free RAM remained above 2 GiB (mid-run observation 3.12 GiB; post-run 4.76 GiB); post-run C: free space 11.58 GiB; GPU 127 MiB used / 0% utilization.
- Added a dynamic free-disk check during inference output writes and SQLite import, preserving the 10 GiB hard stop throughout the run.
- No 1 GiB test, concurrency test, or representative traffic performance claim is made.



## 2026-12-13 — Targeted class-weight diagnostic and experimental runner

- Reviewed the selected primary checkpoint's saved validation metrics at step 5,000 (seed 43). NSL-KDD validation macro-F1 was 91.07%; UNSW-NB15 was 56.56%. UNSW per-class recall was DoS 52.82%, Analysis 22.99%, Backdoor 8.19%, Shellcode 69.55%, Worms 20.00%; the major residual errors are concentrated in the UNSW source.
- The existing unified-head training runner computes one inverse-square-root class-weight vector from pooled NSL-KDD + UNSW training labels. This can underweight classes that are rare within UNSW because the same attack family may have much larger support in NSL-KDD.
- Training-only label counts confirmed UNSW support: Normal 44,800; DoS 9,811; Reconnaissance 8,393; Exploits 26,714; Fuzzers 14,548; Generic 32,000; Analysis 1,600; Backdoor 1,397; Shellcode 906; Worms 104.
- Prepared isolated experimental runner `C:\NOVEL_IDS_runs\run_stage7_11_per_dataset_weights.py`. It computes inverse-square-root, clip-ratio-15 class weights independently per source, uses each source's weights for its corresponding half-batch, records the weights/counts in run_config, and adds 2.5 GiB pre-reference / pre-optimizer plus 2 GiB in-loop RAM hard stops. Stage5/6 hashes and the original runner/checkpoints are unchanged.
- Runner Python compilation passed. Dataset-specific weight calculation passed finite/active-class/absent-class checks. Example UNSW weights: Normal 0.2818, DoS 0.4353, Analysis 1.0778, Backdoor 1.1535, Shellcode 1.4323, Worms 4.2276.
- No training was launched in this diagnostic pass. Free RAM was 4.16 GiB and C: free space 11.24 GiB. Historical Stage7 training logs show free RAM falling below 2 GiB during reference fitting/first optimizer step. The available precomputed cache uses a fixed one-draw augmentation and is not an exact match for the original per-access random augmentation path; it was therefore not silently substituted for a matched comparison.
- Next experiment remains validation-only: compare a matched baseline and per-dataset-weight variant under the same batch size, augmentation protocol, seed and 5,000-step cap. Do not evaluate or tune on independent test partitions. Start only when RAM/disk preflight safely supports the matched runs.


## 2026-12-13 — Matched pooled-vs-per-dataset class-weight experiment (validation only)

- Created isolated runner `C:\NOVEL_IDS_runs\run_stage7_11_per_dataset_weights.py`; production source/checkpoints remain unchanged. Runner compiles and uses the frozen Stage5/Stage6 hashes, seed 43, lambda_CORAL=0.05, unified 12-class head, batch 256 per dataset, 8,000-step cap, 500-step validation cadence, and training-only class weights.
- Matched pooled-weight control completed successfully at `C:\NOVEL_IDS_runs\class_weight_comparison\pooled_seed43_b256_retry2`. Early stopping at step 8,000; best checkpoint at step 5,000; validation mean macro-F1 74.9178% (NSL-KDD macro-F1 93.4739%, UNSW-NB15 macro-F1 56.3617%). At that checkpoint UNSW recall: DoS 54.65%, Analysis 21.05%, Backdoor 6.83%, Worms 20.00%. This is a newly run matched control, not an independent-test result and not a production promotion.
- Earlier baseline records (A seed43 73.8158% validation mean macro-F1) are not identical to this newly reproduced control. Treat the new pooled-vs-per-dataset comparison as a matched pair only; do not merge the values or claim a production improvement until the discrepancy is reconciled.
- Per-dataset-weight variant was prepared and repeatedly preflighted, but no usable validation checkpoint was produced. One attempt stopped at step 92 when free RAM reached 2.10 GiB; later attempts stopped before optimizer start at 2.41–2.47 GiB to preserve the 2 GiB hard floor and a buffer. A 128-per-source batch was rejected because Stage8 CORAL requires at least 256 samples per source. No independent test data were accessed.
- To reduce overhead, the experimental runner now reuses the baseline's raw input memmaps (features only; on-the-fly augmentation remains seeded and generated during training), trims process working set after memmap creation and reference fitting, uses 256-row reference/validation chunks, explicitly releases reference tensors, and keeps runtime RAM hard stops. The matched baseline run itself remained stable above 2 GiB, but the variant needs more RAM headroom before safe training.
- Current blocker: close unused applications / browser windows to free additional RAM before retrying the per-dataset variant. Do not relax the 2 GiB hard stop, reduce the per-source batch below 256, or evaluate the independent test set to compensate.


## 2026-12-23 — Master improvement prompt: Phase 0 integrity and preflight

- Source: master improvement prompt, 2026-12-23.
- Decision: use the latest Stage 6 trainer provenance as the current protected Stage 5 source/config hash record. The older stage5_training.py value 88BFF4FE... matches the pre-repair backup; current EE3D8FE2... is the later recorded current source hash. All eight current protected Stage 5 source/config hashes, the Stage 5 snapshot, and the primary checkpoint match their current recorded values. This is not an unexplained mismatch.
- Implemented new scripts/resource_guard.py; Python compilation and a live preflight passed. No packages installed and no protected file changed.
- Read the earlier per-dataset class-weight logs. Host RAM was the bottleneck: reference fitting reduced free RAM to about 2.86 GiB, then the first optimizer step reduced it to 2.19 GiB (one run safely stopped at step 92 at 2.10 GiB; retry 1 reached 1.90 GiB). Later attempts stopped before optimizer start around 2.40–2.49 GiB. GPU peak was only 467.5 MiB. The new head-only plan avoids repeating Stage 8 reference fitting.
- Test supports were counted only from the saved prediction CSV true_family column. No test features were opened. Full counts are in C:\\NOVEL_IDS_runs\\improve_20261223\\phase0_class_supports.json.
- PLE C row-level validation predictions are absent; the read-only far-subset protocol comparison cannot be computed. Do not regenerate them under this read-only check; continue with full and far validation metrics.


## 2026-12-23 — Phase 2 sampler interpretation (pre-registered)

- Source: master improvement prompt, 2026-12-23.
- The H2 text says sampling probability proportional to count^p while also calling the method class-balanced. A positive exponent on class count would favor majority classes and contradict the minority-class objective. Interpret this as per-row sampling weight proportional to count^(-p), p in {0.5, 0.75}; record this explicitly in the Phase 2 report. H0 remains the current saved capped inverse-sqrt weights; H3 uses per-dataset sqrt-balanced weights capped at 20 times the smallest active-class weight.
- Head-only candidates start from the same frozen primary Stage 11 head and use cached Z_t; this keeps the comparison focused on the loss/sampling changes. No primary checkpoint is overwritten.


## 2026-12-23 — Phase 2 head-loss implementation details (pre-registered)

- Source: master improvement prompt, 2026-12-23.
- H1 uses training-time logit adjustment `logits + tau * log(smoothed per-dataset class prior)` with Laplace-smoothed priors; inference uses the unadjusted logits followed by the same validation-fitted global temperature procedure.
- H0 and all candidates initialize from the same frozen primary Stage 11 classifier state; H0 retrains with the saved current capped inverse-sqrt weights. H1/H2 use unweighted cross-entropy; H3 uses focal loss with per-dataset capped sqrt-balanced weights; H4 adds label smoothing 0.05 to the best H1/H2/H3 configuration.
- Phase 2 uses 5,000 steps per run initially, batch 256 per dataset, AdamW lr 0.0005, weight decay 0.0001, gradient clip 1.0. A 100-step smoke test may reduce steps before launch if the 3-hour cap would be exceeded.


## 2026-12-23 — Phase 3 G1/G2 HGB and ensemble protocol (pre-registered)

- Source: user's 2026-12-23 master improvement prompt.
- Phase 2 H0–H4 produced no candidate satisfying Section 8; primary remains the selected Phase 2 head. Phase 3 therefore uses the frozen primary head as the neural probability reference.
- G1 uses only frozen Z_t features and is the schema-agnostic candidate. G2 concatenates Z_t with the dataset's own preprocessed numeric features and is a source-format ceiling only; it is not evidence of unseen-schema generalization.
- HGB settings: HistGradientBoostingClassifier, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, max_iter<=300, per-dataset sqrt-balanced sample weights. Screening seed 42 plus finalist seeds 43, 44, 45.
- Early-stopping holdout is a 15% GroupShuffleSplit of training rows, grouping exact duplicate raw-numeric feature rows so duplicates cannot cross the fit/early-stop boundary. Manual warm-start checks every 25 iterations; stop after four checks without at least 0.0005 macro-F1 improvement. This check cadence/patience is an implementation detail; the held-out rows remain training-only and are never the project validation/test sets.
- E1 averages primary neural probabilities with G1 HGB probabilities; E2 averages primary neural probabilities with G2 HGB probabilities. HGB contribution weights are searched from 0.0 to 1.0 in 0.1 increments, selected on the far validation subset, with full-validation metrics as the tie-break. Use finalist-seed probabilities for ensemble seed-variance checks.
- Final candidate probabilities receive one pooled/global temperature calibration on validation only. Recompute tau_conf from the 10th percentile of calibrated maximum class probability. Keep the Z_t-based OOD detector unchanged and record tau_ood at the 95th percentile of its validation score distribution.
- Apply one class-bias coordinate-ascent search only to the best Phase 3 candidate: each class bias in [-2.0, 2.0] by 0.25, three passes, objective = mean far-subset macro-F1 + 0.5 * mean full-validation macro-F1 - 0.002 * sum(bias^2).
- Section 8 acceptance remains mandatory: mean far-subset macro-F1 gain >=2.0 percentage points; per-dataset full-validation macro-F1 and accuracy drop no worse than 1.5 points; far-subset macro recall improves; no class with >=50 validation rows loses >10 F1 points; improvement exceeds finalist-seed standard deviation. Select best qualifying candidate by far macro-F1, tie-break by far macro recall. If none qualify, primary remains final.
- No independent-test rows/features are accessed in Phase 3. Training-row Z_t are in-sample with respect to the frozen supervised encoder/head training; this limitation must be disclosed in the final report.


## 2026-12-23 — Phase 3 selector eligibility and threshold guard

Before the Phase 3 selector was launched, code review identified two policy mismatches in the experimental selector: it ranked source-format-specific G2/E2 candidates as eligible for selection, and a non-primary candidate could receive a confidence or OOD threshold below the frozen primary threshold. The selector was corrected so only schema-agnostic G1/E1 candidates can be selected; G2/E2 remain diagnostic/source-format ceilings. Candidate confidence and OOD thresholds are clamped to at least the frozen primary values. The existing HGB run was not restarted or duplicated. No protected files, checkpoints, datasets, or splits were changed. The selector changes are not yet executed or validated; they will be syntax-checked before its single authorized run.


## 2026-12-23 — Selector syntax validation

The edited Phase 3 selector passed Python AST syntax parsing. The HGB training process remained active and was not interrupted. Exact progress at the time of this note: 8/16 models complete; UNSW-NB15 G1 seed 42 was training. An earlier conversational progress count of 10/16 was corrected; the progress JSON is authoritative.


## 2026-12-23 — Resume-attempt enforcement

Review of the already-running `continue_phase3.ps1` shows its on-disk script allows up to three automatic HGB resume attempts. The current HGB process is alive and progressing, so no resume branch has run. The current run will be monitored manually; if the original HGB process exits incomplete, permit only one resume and enforce a hard stop on that resume's failure (do not allow a second resume). No process was restarted or duplicated for this review.

The on-disk `continue_phase3.ps1` was changed to permit only one HGB resume on future launches. This does not alter the already-running PowerShell process's in-memory script; therefore the current process remains subject to manual supervision and the second-failure hard stop.


## 2026-12-23 — HARD STOP: independent-test artifacts opened outside Phase 9

An inspection call inadvertently read the pre-existing Phase C independent-test results.json and the NSL-KDD/UNSW-NB15 independent-test primary prediction CSVs before the authorized Phase 9 step. This violated the explicit rule not to open test data outside Step 4. No new evaluation, tuning, or metric computation was performed in this turn, but stored test results/predictions were exposed. In accordance with the owner's hard-stop rule, Phase 3 HGB and its orchestrator were stopped; the selector and Phase 9 were not run. Last verified Phase 3 progress was 9/16 HGB models complete. See RESUME.md. Any future valid headline test claim requires a newly frozen, genuinely untouched holdout or a revised protocol with explicit prior-exposure disclosure. No protected assets were changed.


## 2026-12-23 — User-directed validation-only Phase 3 continuation

Following the earlier test-artifact exposure hard stop, the user explicitly instructed: “check and continue.” The project was rechecked: no Phase 3 process remained; 9/16 models were complete; the current UNSW-NB15 G1 seed43 state was marked training but had no saved early-stop working checkpoint, so this model must restart from its beginning. Resources passed preflight (5.27 GiB free RAM, 14.78 GiB free C: disk, GPU 0/6 GiB). Continue Phase 3 only using train/validation artifacts and validation metrics; do not open any independent-test artifacts. Phase 9 remains blocked pending a revised test-integrity protocol and a genuinely untouched holdout. Only one HGB resume invocation is authorized; if it fails, stop.

Resume execution details: single invocation started at 14:11:34 under terminal PID 11724; one Python worker is performing the model fit (the other Python process is its launcher/parent, not a second training job). First progress event at 14:12:22: UNSW-NB15 G1 seed43 iteration 25/300, grouped early-stop Macro-F1 0.599731. Resources remained above hard limits. Continue monitoring this one invocation; do not launch another.


### 2026-12-29 — Phase 3 recovery audit and single resume
- Live process inspection found no active Phase 3 HGB worker or selector. The authoritative progress file was at `C:\NOVEL_IDS_runs\improve_20261223\phase3\phase3_hgb_progress.json`: 14/16 models complete; `unsw_nb15/G2/seed44` marked training at iteration 125; seed45 had not yet started. The HGB and orchestrator logs were last updated on 2026-12-23.
- Pre-resume resources: 4.37 GiB free RAM, 18.24 GiB free C: disk, GPU 0/6 GiB. No Python training process was active. PID 11624 was an unrelated Edge renderer, so the old orchestrator's hard-coded PID wait was not used.
- Invoked `phase3_hgb_ensembles.py --resume` exactly once (Desktop Commander session PID 29664). No second HGB resume or parallel training job was started. A conditional watcher (PID 23232) waits for that process to exit, then requires `PHASE3_HGB_COMPLETE` and `model_count=16`, waits 120 seconds, and invokes `phase3_ensemble_select.py` exactly once. If HGB is incomplete, the watcher exits without selection.
- No independent-test artifacts were opened during this recovery. No protected file, checkpoint, dataset or split was modified; no package installation, Git operation or deletion was performed.


## 2026-12-29 — Phase 9 prior-exposure disclosure
- The existing `RESUME.md` records that saved Phase C independent-test results and primary prediction CSVs were inadvertently opened during preparation on 2026-12-23, before the then-authorized Phase 9 step. This prior exposure cannot be undone and the existing primary results must not be described as a newly untouched blind holdout.
- The project owner has now supplied a revised one-go protocol explicitly authorizing Phase 9, including reuse of saved primary predictions when their hashes match and a separate post-selection evaluation only if the selected candidate differs. Proceed only under that revised protocol, with the prior exposure disclosed in the report. Do not use prior test results to select, tune, calibrate, or change the Phase 3 validation decision. The candidate-specific post-selection caveat required by the owner must appear in every table when a non-primary candidate is evaluated.
- No independent-test file was opened during the 2026-12-29 Phase 3 recovery/preparation checks. Phase 9 remains deferred until Phase 3 selection and freeze verification are complete.


### 2026-12-29 — Phase 3 resume-state audit note
- Source review found a resume-state key mismatch in `phase3_hgb_ensembles.py`: `train_one()` restores `best_score` from `work_state['best_score']`, while the progress writer stores the value as `best_grouped_train_macro_f1`. For the resumed `unsw_nb15/G2/seed44` model, this means the earlier score at `best_iter=25` was not restored and the resumed run may choose a later iteration. This issue was identified after the single authorized resume began; the active process was not interrupted or duplicated.
- Scope: the affected model is G2, a source-format ceiling that is ineligible for schema-agnostic selection. All G1 models were already complete before the resume; E1/G1 headline selection is not affected. G2/E2 diagnostic results will be reported separately with this limitation explicitly disclosed and will not be used as shipping candidates. No second resume or corrective retraining will be launched.

## 2026-12-29 — Phase 3 completion, artifact freeze, and GitHub main consolidation

- Phase 3 HGB training completed all 16/16 G1/G2 models. The validation-only selector accepted schema-agnostic candidate G1 under Section 8. The report records mean far-validation macro-F1 0.7873076818 and mean far-validation macro-recall 0.7867125106. These are validation results, not independent-test results; the Phase 3 report records `independent_test_accessed=false`. The report also retains the in-sample Z_t training-feature caveat.
- Model SHA-256 values were checked against the HGB manifest for all 16 models. A freeze manifest was created at `C:\NOVEL_IDS_runs\improve_20261223\phase3\phase3_freeze_manifest_20261229.json`; its 40 listed files were copied to `C:\NOVEL_IDS_runs\phase3_frozen_20261229\` and every copied file hash was verified. The frozen copy contains 40 artifacts plus the manifest (41 files; 23.74 MiB).
- GitHub `main` already contained the PR #2 merge of `novel-ids-project`, but six older project files were absent from its tree because the earlier merge retained their removal from `main`. A separate temporary worktree based on current `origin/main` restored exactly those six files from `origin/novel-ids-project`; their Git blob IDs were verified against the source branch. Commit `7700bcc` (`Restore legacy NOVEL-IDS project assets`) was pushed as a fast-forward to `main`.
- After fetch, `origin/main` and `origin/novel-ids-project` have identical trees; the project branch is an ancestor of `main`. Local `main` was fast-forwarded to `7700bcc`. The `novel-ids-project` branch was not deleted, and the active project worktree was not switched or cleaned.
- Current uncommitted implementation/improvement files were not staged, committed, or pushed. The only GitHub commit in this consolidation was `7700bcc`, containing the six pre-existing files above. No force-push, reset, clean, or deletion was performed.

## 2026-12-29 — Phase 9 pre-test provenance hard stop

- Phase 9 pre-test verification checked 37 provenance items. Thirty-six passed: the Phase C freeze-manifest hash; all other frozen artifact hashes including primary checkpoint/configuration, calibration, Stage5/Stage6, taxonomy, feature schema, test-artifact file hashes, baseline artifacts and evaluator; selected G1 HGB model hashes for seeds 43/44/45 on both datasets; and saved primary independent-test prediction-file hashes.
- One frozen-manifest entry failed: `scripts/phaseC_recovery_execute.py` (`phaseC_recovery_evaluator`) expected SHA-256 `5b20ab90ee76f3872e65fc0fc9e76402f8abc55719da9d0eae6f2f363d2ecd3d`, actual SHA-256 `a63b65debd48127e94825f5d51e205f877de33219dd6338f907be7ba231c8cb2`.
- This is a provenance-hash mismatch and therefore a hard stop under the revised one-go protocol. No independent-test feature arrays were loaded, no Phase 9 evaluation process was launched, and no metrics were computed. The saved primary prediction files were hash-checked only; they were not read or reused yet.
- Resources at the check: 5.59 GiB free RAM and 16.98 GiB free C: disk. The mismatch, not a resource limit, stopped Phase 9.
- Do not silently rewrite the old freeze manifest, rerun the one-shot evaluation, tune, retrain, or change thresholds. Reconcile the evaluator-script provenance and establish an auditable approved Phase 9 manifest before any test-feature access. Prior exposure of saved Phase C test results/predictions remains disclosed and cannot be represented as a fresh blind holdout.
