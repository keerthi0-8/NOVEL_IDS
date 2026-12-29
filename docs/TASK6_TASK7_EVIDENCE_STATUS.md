# Task 6 and Task 7 — evidence-based continuation status

**Prepared:** 2026-12-23  
**Source:** existing frozen project documentation and saved Phase C reports. No model inference, training, threshold tuning, or test-partition reopening was performed for this note.

## Task 6 — missed UNSW predictions

The saved independent UNSW-NB15 evaluation contains 73,791 rows. The primary model's overall accuracy is 76.1692% and macro-F1 is 46.0816%.

| True class | Support | Correct | Recall | Main wrong predictions |
|---|---:|---:|---:|---|
| UNSW_Analysis | 552 | 0 | 0.00% | 463 → DoS; 44 → UNSW_Exploits; 42 → Normal; 2 → Fuzzers; 1 → Backdoor |
| UNSW_Backdoor | 579 | 23 | 3.97% | 469 → DoS; 75 → UNSW_Exploits; 7 → Shellcode; 4 → Normal; 3 → Fuzzers; 2 → Probe_Recon |

### Interpretation

- **Analysis:** 463/552 (83.9%) are routed to DoS. The model is not merely uncertain on this class; its learned decision boundary systematically confuses Analysis with DoS.
- **Backdoor:** 469/579 (81.0%) are routed to DoS, and another 75/579 (12.9%) to Exploits. Only 23/579 (4.0%) are correctly identified.
- Both classes have non-zero training and validation support in the project taxonomy/count record (Analysis: 1,600 train / 361 validation; Backdoor: 1,397 train / 293 validation). Thus, the test failure cannot be explained by those classes being entirely absent from training.
- The confusion pattern suggests class overlap or inadequate discriminative features, plus a possible imbalance/calibration effect. It does **not** establish the cause; feature-level error inspection and controlled loss experiments would be needed.

### Class-weighted loss versus focal loss

- The approved Stage 11 implementation uses class-weighted cross-entropy; class weights are computed from training labels only.
- Existing validation calibration/bias evidence reports UNSW macro-F1 changing from 0.56557 to 0.58440 after a separate per-class log-probability bias adjustment. This is **not** a focal-loss comparison and must not be presented as one.
- The production Stage 11 classifier remains on the approved class-weighted cross-entropy path. The Task 6 focal-loss comparison is a separate experimental run and must not replace or modify that production baseline.
- The user explicitly approved the separate focal-loss comparison on 2026-12-23, with Stage 5/6 kept frozen. An isolated `ClassWeightedFocalLoss` implementation now exists in `src/novel_ids/classification/experimental_losses.py`; it leaves `Stage11Classifier` and the production CE path unchanged. Its eight CPU unit tests passed, including exact gamma-zero equivalence to weighted cross-entropy.
- Actual focal-loss training still requires the approved Stage 5/6 checkpoint snapshots and the matching train/validation input and label artifacts. The 2026-12-24 audit located the checkpoint/label bundle in the user's uploaded Library, and both checkpoint SHA-256 values match the approved hashes. The bundle has been prepared for transfer to the connected Windows project; the checkpoints and label files are not yet installed on that device.

**Task 6 status:** missed-prediction analysis completed from saved metrics; class-weighted vs focal-loss training comparison remains unexecuted and is explicitly recorded as a limitation.

## Task 7 — OOD rejection evidence

The implemented OOD components are:
1. calibrated maximum-softmax confidence (used by the Uncertain threshold);
2. energy score from logits;
3. class-conditional Mahalanobis distance on the Transformer representation;
4. the approved combined score, formed by averaging the source-training z-scored Mahalanobis and energy scores.

The approved decision precedence is Unfamiliar when combined OOD score exceeds the validation-fitted threshold; otherwise Uncertain when calibrated confidence is below its validation threshold; otherwise Normal or Known attack.

### Saved independent-test evidence (historical one-shot evaluation)

| Dataset | Rows | Combined OOD AUROC | AUPR | FPR at 95% TPR | Interpretation |
|---|---:|---:|---:|---:|---|
| NSL-KDD | 21,880 | 0.879961 | 0.577862 | 0.358382 | Test-only attack rows provide an OOD proxy; ranking signal exists but false-positive rate is substantial. |
| UNSW-NB15 | 73,791 | Undefined | Undefined | Undefined | No positive OOD-proxy examples in the approved partition; these metrics cannot be calculated. |

NSL-KDD had 3,715 test-only attack rows used as OOD positives. The saved selective decisions were 10,965 Normal, 7,453 Known attack, and 3,462 Unfamiliar. For confidence-ranked selective coverage, accuracy among the highest-confidence 10%, 20%, 50%, and 100% of rows was 100.0%, 98.88%, 98.53%, and 78.97%, respectively.

UNSW-NB15 saved decisions were 25,971 Normal, 35,776 Known attack, 6,418 Uncertain, and 5,626 Unfamiliar. Confidence-ranked accuracy among the highest-confidence 10%, 20%, 30%, 40%, and 50% of rows was 100.0%, 100.0%, 100.0%, 100.0%, and 99.967%, respectively. These are selective-coverage summaries, not a separate energy-vs-Mahalanobis ablation.

### Limits and interpretation

- The combined OOD score has saved test metrics for NSL-KDD only. The saved report does not provide separate energy-only and Mahalanobis-only AUROC/AUPR/coverage tables, so their individual comparative performance cannot be claimed.
- UNSW's OOD metrics are undefined because the partition has zero positive OOD-proxy examples; this is not an OOD detector pass.
- The held-out attack family development protocol in the approval register is distinct from the historical test-only OOD proxy above. The current saved report does not contain a separate controlled held-out-family comparison for each of confidence, energy, Mahalanobis, and combined scores.
- Source-test partitions are closed under the one-shot protocol. Do not rerun inference or tune thresholds on them.

**Task 7 status:** OOD components and decision policy are implemented and synthetic-checked; saved combined-score and confidence-coverage evidence is documented. A complete held-out-family comparison of all four scores with coverage and rejection errors is not evidenced by the available reports and is not claimed complete.

## Integrity and next safe step

- Stage 5 and Stage 6 remain frozen.
- No saved test predictions or thresholds were modified.
- No training or inference was run as part of this evidence note.
- This note is a reconciliation of existing evidence, not a new experimental result.


## Additional evidence recovered from the 2026-12-23 experiment ZIP

The ZIP was inspected in place (without extracting or modifying the existing repository). It contains the approved train/validation input tensors and preprocessing artifacts, validation split manifests, feature identity vectors, Stage 7–11 scripts, and saved multi-seed experiment records. In particular, `NOVEL_IDS_runs/class_weight_comparison/pooled_seed43_b256_retry2/` contains a completed 8,000-step run with 16 validation checkpoints. Its run configuration records pooled class weighting, seed 43, batch size 256, learning rate 0.0005, and the frozen Stage 5/6 hashes matching the approved checkpoints.

At the selected validation checkpoint (step 5,000), the saved mean of the two dataset macro-F1 values was 0.749178. NSL-KDD validation macro-F1 was 0.934739; UNSW-NB15 validation macro-F1 was 0.563617. On UNSW validation, `UNSW_Analysis` had precision 0.31799, recall 0.21053, F1 0.25333 (support 361); `UNSW_Backdoor` had precision 0.60606, recall 0.06826, F1 0.12270 (support 293). These are validation results from a saved class-weighted run, not independent-test results and not a focal-loss comparison. The run completed 8,000 steps and early-stopped at the final validation after six non-improving checks; its best checkpoint hash is recorded in the ZIP's result JSON.

The ZIP also contains completed Stage 7–11 CORAL screening runs across seeds 42–44 and multiple CORAL weights, with validation histories and configs. These are existing training/validation results and do not establish the requested Task 7 held-out-family OOD score comparison. The archive does not contain a saved Task 7 held-out-family result set or separate energy-only/Mahalanobis-only evaluation tables. The current `run_phaseD_lodo.py` additionally expects Stage 5/6 checkpoint files at `C:\\NOVEL_IDS_runs\\stage6\\...`, and its LODO protocol is cross-dataset shared-class validation, not the specific withheld-attack-family experiment; it must not be substituted for that experiment.

The ZIP contains the feature identity vectors and preprocessors under `NOVEL_IDS_Project/data/processed/unified_representation/`, and the Stage 6 train/validation input tensors under `NOVEL_IDS_Project/data/interim/stage6_trainval_only/`. Its Stage 6 input directory listing did not show the separate label files expected by `run_phaseD_lodo.py`; those labels were supplied in the previously received checkpoint/label bundle. No model checkpoints for the Stage 7–11 runs were found in this ZIP (the only `.pt` entry in the inspected project data was the feature identity encoder), so saved metrics can be audited but the exact run cannot be resumed from its checkpoint using this ZIP alone.

**Updated conclusion:** the recovered ZIP adds substantial verified source and validation evidence, including a completed class-weighted training run. It does not contain a focal-loss run or the required held-out-family OOD results. Those two comparisons remain unverified/uncompleted; no test partition was reopened and no frozen Stage 5/6 artifact was changed during this inspection.


## Execution environment and archive safety check (2026-12-23)

The connected Windows environment was checked before attempting any new training: Python 3.13 has PyTorch 2.14.1+cpu, `torch.cuda.is_available()` is False, and `nvidia-smi` is unavailable. NumPy, pandas, scikit-learn and joblib are installed; pytest is not installed. The approved `scripts/run_phaseD_lodo.py` explicitly refuses to run without CUDA, verifies the frozen Stage 5/6 checkpoint hashes at `C:\\NOVEL_IDS_runs\\stage6\\...`, and expects the extracted input directory at `data/interim/stage6_trainval_only`. Therefore it was not launched: doing so would fail its preflight and there is no GPU-backed execution environment on this connected machine.

The 651,293,226-byte experiment ZIP contains the train/validation Stage 7–11 cache arrays and a 277 MB NSL / 382 MB UNSW Phase-B cache payload, plus CIC-IDS2017 prediction comparisons and validation reports. It contains no Stage 5 or Stage 6 `best.pt` checkpoint entries. The separate checkpoint ZIP was materialized in the ChatGPT runtime and its four files/hashes were verified earlier, but those checkpoint bytes have not been transferred onto the connected Windows computer; the remote machine's expected `C:\\NOVEL_IDS_runs\\stage6\\...` checkpoint paths are absent. The checkpoint ZIP is available as a separate small archive, but its local ChatGPT runtime path is not directly accessible to the remote Windows process.

The experiment ZIP remains in `experiment_inputs/` and was inspected in-place; no bulk extraction was performed. The new `experiment_inputs/` directory is a local untracked item and should be excluded from Git commits. No training, source-test evaluation, checkpoint modification, or threshold tuning was performed during this environment check.


## Final smoke verification

Using the connected Python 3.13 / PyTorch CPU environment, the Stage 11 energy-score function returned finite values on a controlled input, and the Stage 12 decision policy returned the expected `Normal`, `Uncertain`, and `Unfamiliar` outputs for three controlled examples. This is a focused synthetic smoke check only; it does not replace the unavailable pytest suite or a held-out-family evaluation.


## CPU supplementary analysis — CIC-IDS2017 saved prediction CSVs (2026-12-23)

The 147,399,814-byte `cic_ids2017_all_variant_predictions.csv` was extracted to the Windows temporary directory and streamed with Python's standard-library CSV reader (no GPU, pandas, or model execution required). It contains 93,407 rows and prediction records for seven variants. True-family counts: Normal 15,000; DoS 50,743; Probe_Recon 15,000; NonShared 12,664.

For each of the seven variants (`primary_full_seed43`, `shared_only_seed42`, `shared_only_seed43`, `fixed_gate1_seed42`, `fixed_gate1_seed43`, `adaptive_gate_seed42`, `adaptive_gate_seed43`), all 93,407 rows were assigned `Unfamiliar`. Thus observed coverage (non-Unfamiliar decisions) is 0%, and the normal-row false-rejection rate is 100% (15,000/15,000). All 78,407 non-Normal rows were also rejected as Unfamiliar. This is an external CIC dataset-shift diagnostic, not a calibrated held-out-attack-family Task 7 result. It demonstrates over-rejection under this external distribution; it must not be presented as successful OOD discrimination.

Mean confidence / mean combined OOD score by variant:
- primary_full_seed43: 0.78838 / 29.65345
- shared_only_seed42: 0.78782 / 20.15011
- shared_only_seed43: 0.75871 / 20.24125
- fixed_gate1_seed42: 0.77038 / 14.65636
- fixed_gate1_seed43: 0.82012 / 14.68618
- adaptive_gate_seed42: 0.72219 / 37.29959
- adaptive_gate_seed43: 0.71306 / 35.90836

The separate `cic_ids2017_same_rows_predictions.csv` (47,208,866 bytes) contains 93,407 rows; its primary_full decisions were also all `Unfamiliar`. True-family means for that primary variant: Normal n=15,000 mean confidence 0.8085 mean OOD 42.2606; DoS n=50,743 mean confidence 0.7919 mean OOD 22.0874; Probe_Recon n=15,000 mean confidence 0.7071 mean OOD 43.8217; NonShared n=12,664 mean confidence 0.8468 mean OOD 28.2553.

Interpretation/limitations: confidence alone is not a substitute for a known-vs-OOD label, and the combined OOD score is already thresholded in these saved decisions. The CSVs do not expose separate energy and Mahalanobis columns, so no independent score ablation or AUROC/AUPR can be validly computed from these columns. No thresholds were changed and no source-test partitions were used. This CPU analysis is supplementary evidence only; it does not complete the approved withheld-family development protocol.


## Additional class-weighted validation detail

The pooled seed-43 class-weighted run's saved latest-validation snapshot reports UNSW macro-F1 0.53882. On that snapshot, UNSW_Analysis precision 0.44037, recall 0.13296, F1 0.20426 (support 361); UNSW_Backdoor precision 0.51429, recall 0.12287, F1 0.19835 (support 293). NSL macro-F1 is 0.93446; NSL_R2L F1 0.91647 (support 201) and NSL_U2R F1 0.76190 (support 10). The run's best pooled mean validation macro-F1 was 0.74918 at step 5,000; the values above are from the latest snapshot and must not be mixed with best-step values. These are validation-only records, not independent-test results. They document that the rare UNSW classes remain difficult under class weighting; focal-loss training remains unrun because it would change the approved Stage 11 objective without an approval override.

## CIC-IDS2017 base-classifier diagnostic beneath the OOD rejection layer (2026-12-23)

The saved `cic_ids2017_all_variant_predictions.csv` includes each variant's `predicted_family` as well as its final Stage 12 decision. This permits a separate diagnostic of the classifier's pre-rejection family guess. These are external CIC-IDS2017 rows, not the approved source-test evaluation or held-out-family Task 7 protocol. The counts below are exact-family matches against the CSV's `true_family`; `Other` is retained as an unmatched prediction category. All variants still issue the final `Unfamiliar` decision for every row, so these base-classifier figures do not represent accepted system coverage.

| Variant | Normal correct / 15,000 | DoS correct / 50,743 | Probe_Recon correct / 15,000 | NonShared correct / 12,664 |
|---|---:|---:|---:|---:|
| primary_full_seed43 | 1,809 (12.06%) | 807 (1.59%) | 8,641 (57.61%) | 0 (0%) |
| shared_only_seed42 | 4,951 (33.01%) | 32,099 (63.26%) | 7 (0.05%) | 0 (0%) |
| shared_only_seed43 | 5,217 (34.78%) | 32,144 (63.35%) | 25 (0.17%) | 0 (0%) |
| fixed_gate1_seed42 | 7,246 (48.31%) | 8,711 (17.17%) | 8,211 (54.74%) | 0 (0%) |
| fixed_gate1_seed43 | 8,575 (57.17%) | 30,588 (60.28%) | 5,411 (36.07%) | 0 (0%) |
| adaptive_gate_seed42 | 1,924 (12.83%) | 1,049 (2.07%) | 1,846 (12.31%) | 0 (0%) |
| adaptive_gate_seed43 | 2,594 (17.29%) | 68 (0.13%) | 10,673 (71.15%) | 0 (0%) |

Interpretation: the OOD rejection layer masks materially different classifier behaviors. For example, `shared_only_seed43` gives a 63.35% exact DoS-family match rate but only 0.17% Probe_Recon, while `adaptive_gate_seed43` gives 71.15% Probe_Recon but 0.13% DoS. `fixed_gate1_seed43` is the strongest of these variants on Normal (57.17%) and DoS (60.28%) simultaneously, but remains weak on Probe_Recon (36.07%). None recognizes NonShared as an exact known family. These results are diagnostic evidence of external dataset-shift and class-mapping limitations, not a basis for selecting a model or changing thresholds; no tuning was performed.

## Saved validation diagnostic and head-screening records (2026-12-23)

### Phase 1: nearest-training-distance validation diagnostic

The archive contains a separate frozen-embedding validation diagnostic (`improve_20261223/phase1/phase1_validation_diagnostics.json`). Its FAR subset is explicitly defined as the top 30% of validation rows by nearest-training Euclidean distance, using selected preprocessed numeric features, a training subsample capped at 60,000 (seed 42), and 128-row validation chunks. This is a distance-based far-from-training subset, **not** the conventional false-alarm rate (FAR) metric. The saved report gives:

| Dataset / subset | Rows | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| NSL-KDD full validation | 25,074 | 99.66% | 91.41% | 91.21% | 91.03% |
| NSL-KDD far-distance subset | 7,523 | 99.14% | 87.50% | 90.62% | 88.65% |
| UNSW-NB15 full validation | 32,999 | 79.69% | 63.62% | 56.67% | 56.56% |
| UNSW-NB15 far-distance subset | 9,900 | 80.25% | 60.35% | 56.25% | 54.56% |

The largest weakness remains UNSW minority families. On full UNSW validation, Analysis F1 is 0.258 (recall 0.230; support 361), Backdoor F1 is 0.145 (recall 0.082; support 293), and Worms F1 is 0.294 (recall 0.200; support 25). On the far-distance subset, Analysis F1 is 0.404 (recall 0.659; support 123), Backdoor F1 is 0.329 (recall 0.224; support 58), and Worms F1 is 0.154 (recall 0.111; support 9). NSL U2R has only 10 full-validation examples and 9 far-distance examples, so its F1 estimates are highly uncertain. The saved diagnostic says the PLE C FAR protocol cannot be reconstructed because row-level validation predictions are absent. These are validation-only diagnostics, not independent-test results.

### Phase 2: candidate head screening and acceptance

The saved phase2 head-screening experiment tested H0 (baseline), H1 (distance/threshold variants), H2 (sampling variants), H3 (gamma variants), and H4 (label smoothing). Seed-42 screening objective / far-distance macro-recall values were:

| Candidate | Objective | Far-distance macro recall |
|---|---:|---:|
| H0 baseline | 0.7221 | 0.7668 |
| H1, tau 0.5 | 0.7097 | 0.8172 |
| H1, tau 1.0 | 0.6021 | 0.8452 |
| H2, p 0.5 | 0.7050 | 0.7903 |
| H2, p 0.75 | 0.6736 | 0.8290 |
| H3, gamma 1 | 0.7152 | 0.7945 |
| H3, gamma 2 | 0.7221 | 0.8018 |
| H4, label smoothing 0.05 | 0.7174 | 0.7921 |

The three-seed finalist acceptance record explicitly rejects both H3 gamma=2 and H4. H3 gamma=2 improved mean far-distance macro-F1 over the primary by only 0.00053 (mean 0.71660 vs 0.71607), below seed variability; it also failed the full-validation macro-F1 no-drop requirement. H4 reduced mean far-distance macro-F1 by 0.00428 and failed both full-validation macro-F1 and accuracy no-drop requirements. The saved conclusion is `no candidate qualified; primary model remains selected`. This is a useful negative result: the tested candidate heads do not justify replacing the primary model. No new model was selected or deployed from these records.

The phase2 archive contains six JSON records only and does not include the head checkpoint weights referenced by their original Windows paths. Therefore this analysis is a review of recorded metrics, not a reproducible rerun of those head experiments.

### Stage 7–11 CORAL-weight screening across saved seeds

| CORAL weight | Seed | Steps completed | Best step | Best validation macro-F1 |
|---:|---:|---:|---:|---:|
| 0.00 | 42 | 9,000 | 6,000 | 0.737236 |
| 0.00 | 43 | 7,000 | 4,000 | 0.744907 |
| 0.00 | 44 | 11,500 | 8,500 | 0.737700 |
| 0.05 | 42 | 9,000 | 6,000 | 0.729957 |
| 0.05 | 43 | 8,000 | 5,000 | 0.738158 |
| 0.05 | 44 | 7,000 | 4,000 | 0.732792 |
| 0.20 | 42 | 10,000 | 7,000 | 0.736893 |
| 1.00 | 42 | 9,000 | 6,000 | 0.734920 |

Within these saved runs, lambda=0.00 has the highest best-validation macro-F1 for each of the three seeds where it was tested. At seed 42, lambda=0.00 (0.737236) also exceeds 0.05 (0.729957), 0.20 (0.736893), and 1.00 (0.734920). This is a validation screening observation, not authorization to change the approved lambda=0.05 configuration or to select a new checkpoint. The seed coverage is unbalanced for lambda=0.20 and 1.00 (one seed each), and the saved records do not provide a controlled, paired statistical test.

No test-set evaluation, threshold adjustment, training, or checkpoint modification was performed in this continuation. Existing Stage5/6 hash references in the recorded Stage7–11 results remain consistent with the approved hashes documented above.

### Minority-family detail at saved best validation checkpoints

To avoid relying only on the pooled macro-F1 summary, the saved Stage7–11 histories were also inspected at each run's recorded best step. For the approved lambda=0.05 runs, UNSW Analysis / Backdoor validation F1 and recall were:

| Seed | Analysis F1 (recall) | Backdoor F1 (recall) |
|---:|---:|---:|
| 42 | 0.2946 (0.3019) | 0.2086 (0.1331) |
| 43 | 0.2582 (0.2299) | 0.1455 (0.0819) |
| 44 | 0.2630 (0.2382) | 0.1889 (0.1160) |

For comparison, lambda=0.00 produced Analysis / Backdoor F1 of 0.2876 / 0.2082 (seed 42), 0.2799 / 0.1858 (seed 43), and 0.2924 / 0.2022 (seed 44). The lambda=0.20 seed-42 run gave 0.2337 / 0.1880; lambda=1.00 seed-42 gave 0.2926 / 0.2175. These values show that no single CORAL setting consistently fixes both rare families, and the differences are validation-only. They do not authorize changing the approved lambda=0.05 setting.

At the class-weighted run's recorded best step 5,000 (seed 43), NSL-KDD macro-F1 was 0.934739 and UNSW-NB15 macro-F1 was 0.563617 (pooled mean 0.749178). UNSW Analysis had precision 0.3180, recall 0.2105, F1 0.2533 (support 361); Backdoor had precision 0.6061, recall 0.0683, F1 0.1227 (support 293). NSL R2L F1 was 0.9327 (support 201), and NSL U2R F1 was 0.7500 (support 10). This gives the exact best-step snapshot for the class-weighted validation comparison. It remains distinct from the latest-step snapshot reported earlier.

## Final CPU code-integrity checks for this continuation

- Python syntax compilation completed for 157 files across `src`, `scripts`, and `tests`: zero syntax errors.
- A deterministic Stage11/Stage12 smoke check ran under the installed Python 3.13 CPU environment. It exercised finite energy scoring, fitting/scoring a small synthetic 128-dimensional class-conditional Mahalanobis model, fitting/scoring the source-score combiner, and the Stage12 precedence. Expected decisions `Normal`, `Uncertain`, `Unfamiliar` were returned; all score outputs were finite.
- The full pytest suite was not run because pytest is not installed in either connected Python 3.11 or 3.13 environment. The smoke check is not a substitute for the full suite.
- No training, source-test inference, threshold fitting, model selection, checkpoint writes, or changes to frozen Stage5/6 artifacts occurred.


## Supplementary validation robustness diagnostics (2026-12-23)

The archive also contains `NOVEL_IDS_runs/improve_20261223/phase1/phase1_validation_diagnostics.json`. These are saved validation diagnostics, not independent-test results and not a replacement for the approved Task 6/7 protocols.

### Full validation snapshot

| Dataset | Rows | Accuracy | Macro precision | Macro recall | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| NSL-KDD | 25,074 | 99.661% | 91.405% | 91.210% | 91.032% | 99.667% |
| UNSW-NB15 | 32,999 | 79.687% | 63.623% | 56.669% | 56.557% | 80.095% |

NSL-KDD minority-class validation F1: R2L 0.8945 (support 201), U2R 0.6667 (support 10). UNSW-NB15 minority-family validation F1: Analysis 0.2578 (support 361), Backdoor 0.1455 (support 293), Worms 0.2941 (support 25), Shellcode 0.5258 (support 220).

### Nearest-neighbour distance / far-subset diagnostic

The saved diagnostic defines a far subset as the top 30% of validation rows by nearest-training Euclidean distance in selected preprocessed numeric features. This is a validation-only distance stress slice, not an OOD test and not a held-out-family experiment.

| Dataset | Far-subset rows | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| NSL-KDD | 7,523 | 99.136% | 88.653% | 99.165% |
| UNSW-NB15 | 9,900 | 80.253% | 54.560% | 79.746% |

For UNSW Analysis, far-subset recall/F1 were 0.6585/0.4040 (support 123), compared with full-validation recall/F1 0.2299/0.2578 (support 361). For Backdoor, far-subset recall/F1 were 0.2241/0.3291 (support 58), compared with full-validation 0.0819/0.1455 (support 293). This counterintuitive increase must not be interpreted as improved generalization: the far subset has a different class composition and smaller supports. Confusion counts in the full validation snapshot show Analysis most often confused with DoS (169) and Exploits (79); Backdoor most often with DoS (153) and Exploits (95). These remain validation observations.

The diagnostic explicitly notes that a PLE-C FAR protocol cannot be reconstructed from the saved row-level validation predictions because its folder contains aggregate history but no row-level prediction array.

### CIC-IDS2017 same-row comparison cross-check

The saved two-seed CIC comparison confirms that the best available fixed-gate seed-43 variant has shared-family macro-F1 0.494605, versus 0.343917 for shared-only seed 43 and 0.136131 for the primary full seed-43 model. However, all 93,407 rows are still marked Unfamiliar (0% accepted coverage) by the frozen decision layer. The comparison is only two seeds and does not satisfy the required five-seed experiment; it also lacks the full set of specified ablations. It is external-dataset diagnostic evidence only, not a completed Task 7 withheld-family test.

### Interpretation and limits

- The validation diagnostics reinforce that UNSW Analysis and Backdoor remain weak classes, but they do not replace the previously documented independent-test error analysis.
- High NSL-KDD validation metrics should not be compared directly with independent-test performance as though they were the same split.
- The CIC forced best-guess classification metrics are distinct from accepted coverage; 0% accepted coverage means the OOD/decision layer rejected every row despite those underlying class predictions.
- No threshold, loss, architecture, checkpoint, or protected Stage5/6 artifact was changed. No test partition was rerun or used for model selection.


## Pytest execution update (2026-12-23, supersedes the earlier note that pytest was unavailable)

Pytest 9.2.0 was installed into the connected Python 3.13 user environment (no repository dependency file was changed). The project tests were then run with `PYTHONPATH=src` so the `src/novel_ids` package could be imported.

- Focused Stage 7–12 suite: **44 passed**, 1 third-party deprecation warning. Covered adaptive fusion, Stage 8/9 alignment, Stage 10 Transformer, Stage 11 classifier/calibration/metrics/OOD/taxonomy, and Stage 12 decision policy.
- Full suite: **164 passed, 35 failed**, 1 third-party deprecation warning (199 tests total).
- Most full-suite failures are environment/artifact availability failures: this Git working copy does not contain the `data/processed/unified_representation` registry/preprocessor files or `data/interim/validation_splits` joblib artifacts required by the tests. The archive includes some cached validation inputs/manifests but does not restore the complete canonical data tree at the paths expected by the test suite.
- One additional code-level failure is `tests/test_dual_encoder.py::test_synthetic_onboarding_path_handles_reordered_and_new_schema`: the test passes `declared_feature_transforms`, but `DualEncoder.forward()` does not accept that keyword. This needs a source/test contract review before any code edit; no code was changed in this run.
- The focused Stage 7–12 tests passed despite the missing dataset artifacts, giving direct test-suite evidence for those stages. The full-suite result is not a clean pass and must be reported as such.

No source code, configs, data files, checkpoints, thresholds, or protected Stage5/6 artifacts were modified by test execution. Only the evidence report was appended; the pytest installation was confined to the user's Python 3.13 environment.


## Archive re-audit and restored data inputs (2026-12-23)

The connected project ZIP was re-opened and audited directly. It contains 307 entries. Eighteen data artifacts under `data/processed/unified_representation`, `data/interim/validation_splits`, and `data/interim/stage6_trainval_only` were absent from this Git working copy and were safely extracted into their matching project-relative paths. No existing destination files were overwritten. The restored data tree contains 92,026,436 bytes across those 18 files. The ZIP itself remains under the locally excluded `experiment_inputs/` directory.

Important correction to the earlier preliminary description: the ZIP does **not** contain Stage 5 or Stage 6 model checkpoint weights. Its only `.pt` file is `feature_identity_encoder.pt`, which is a feature-identity encoder artifact and is not a Stage 5/6 model checkpoint. The ZIP also contains no saved held-out-family split or explicit Task 7 held-out run artifact, and no focal-loss run output. It does contain Stage 7-11 scripts, cached representations, validation histories, logs, and result JSON records. Do not mistake those records or the feature-identity encoder for the missing frozen model checkpoints.

The archive's cached Stage 7-11 arrays are `Z_s`/`Z_d`-derived representations and availability masks; they do not provide a verified Stage 10 `Z_t` feature set paired with the required held-out attack-family protocol. Therefore they are not sufficient by themselves to claim a faithful Stage 11 focal-loss retraining or a complete held-out OOD experiment. A standalone head trained on a different representation would be a different experiment and must not be presented as the approved comparison.

## Full test rerun after restoring archived data (2026-12-23)

The full suite was rerun after restoring the 18 archived data artifacts: **168 passed, 31 failed, 29 warnings** (199 tests total; 91.52 seconds). This improves on the prior 164 passed / 35 failed run. Most remaining failures are caused by serialized pandas artifacts that cannot be unpickled in the connected Python 3.13 environment (`TypeError: StringDtype.__init__() takes from 1 to 2 positional arguments but 3 were given`), consistent with a pandas serialization-version mismatch. Two evaluation-index/sidecar files referenced by tests are also absent from the archive. One code-level contract mismatch remains: `DualEncoder.forward()` rejects the `declared_feature_transforms` keyword passed by `test_synthetic_onboarding_path_handles_reordered_and_new_schema`. No source changes were made to address this because the expected compatibility behavior needs review before changing the implementation.

The 44-test focused Stage 7-12 suite is being rerun separately after restoration; its result will be recorded when the process finishes. No source code, approved configuration, model weights, thresholds, or test-set outputs were changed by this archive extraction or test execution.

## Task 6 approval update (2026-12-23)

The project owner explicitly approved a separate focal-loss comparison for Task 6 in this conversation. This authorizes a distinct focal-loss experiment for comparison with the approved class-weighted cross-entropy baseline; it does not authorize overwriting the baseline, modifying frozen Stage 5/6, or changing the primary approved Stage 11 configuration. The focal-loss comparison remains **not run** because the connected ZIP does not include the frozen Stage 5/6 checkpoint weights needed to reproduce the approved Stage 7-11 training path. Existing class-weighted results and UNSW Analysis/Backdoor error analysis remain available as validation evidence; they must not be described as a completed focal-loss comparison.

## Task 7 completion boundary after archive audit

Existing combined OOD historical results and CIC-IDS2017 external-dataset diagnostics remain reportable with their stated caveats. The archive does not include the held-out attack-family split and does not include the Stage 5/6 model checkpoint weights needed to reproduce the approved inference/training path. It also does not contain separate, comparable confidence-only, energy-only, and Mahalanobis-only result tables. Consequently, the complete approved Task 7 held-out-family and score-ablation experiment remains pending. Do not relabel the CIC external-dataset diagnostic as a held-out-family test.


### Focused Stage 7-12 test rerun result

After restoring the archived data inputs, the focused Stage 7-12 suite completed with **44 passed, 1 warning, 22.31 seconds**. This independently confirms the existing unit-test coverage for adaptive fusion, selective alignment, Stage 10 Transformer, Stage 11 classification/calibration/metrics/OOD/taxonomy, and Stage 12 decision precedence. It does not replace the incomplete full-suite result or the missing end-to-end Task 7 held-out-family experiment.


## Test-contract correction and full-suite rerun (2026-12-23)

A test-only contract issue was isolated in `tests/test_dual_encoder.py::test_synthetic_onboarding_path_handles_reordered_and_new_schema`. The onboarding builder intentionally returns both model inputs and audit metadata (including declared value transforms and normalization details), while `DualEncoder.forward()` accepts only model inputs. The test previously removed only two metadata keys and accidentally forwarded the remaining audit metadata as unexpected keyword arguments. The test now explicitly selects the nine supported model-input fields before calling the model. No production model code was changed.

Verification after this test correction:
- The previously failing synthetic onboarding test: **1 passed**.
- The complete `tests/test_dual_encoder.py` module: **19 passed**, 1 third-party deprecation warning.
- Full repository suite: **169 passed, 30 failed, 29 warnings** (199 tests; 69.50 seconds). This is one more passing and one fewer failing test than the preceding 168 passed / 31 failed run.

The remaining failures are concentrated in unavailable or incompatible serialized artifacts and version mismatches: pandas joblib objects, scikit-learn serialized vectorizers/transformers saved with version 1.9.1 but loaded under 1.6.1, missing evaluation-index/sidecar artifacts, and related stage-5 checkpoint/training tests. The current full-suite failure list is recorded in the test output; no broad source changes were made to mask these environment/data compatibility issues.

Git/source integrity: only this evidence report and the test-input filtering in `tests/test_dual_encoder.py` were changed during this correction. No model weights, approved configs, thresholds, protected Stage 5/6 components, or source-test predictions were changed. No commit or push was made.


A final focused Stage 7-12 rerun after the test-contract correction completed with **44 passed, 1 third-party deprecation warning, 23.55 seconds**. The correction is confined to the onboarding test's model-input selection; the Stage 7-12 implementation and experiment artifacts remain unchanged.


## Experimental focal-loss implementation preparation (2026-12-24)

A standalone experimental loss component was added at `src/novel_ids/classification/experimental_losses.py` for the separately approved Task 6 comparison. It is intentionally isolated from `Stage11Classifier` and does not change the approved production class-weighted cross-entropy path or any frozen Stage 5/6 component.

The new `ClassWeightedFocalLoss` supports configurable gamma, optional class weights, and none/mean/sum reductions. Its mean reduction is normalized by the sum of target-class weights; therefore, gamma=0 matches PyTorch class-weighted cross-entropy exactly. This provides a controlled starting point for a later comparison without changing the primary model.

Verification: `tests/test_experimental_focal_loss.py` completed with **8 passed** on the connected Python 3.13 CPU environment. Tests cover gamma-zero equivalence to weighted cross-entropy, finite loss/gradients for positive gamma, reduction behavior, and invalid-input validation.

This is implementation and unit-test preparation only. It is **not** a focal-loss training run or a measured Task 6 comparison. The required frozen Stage 5/6 model checkpoints are still not present on the connected Windows device, so no experiment was launched and no baseline or protected artifact was changed.


Combined regression verification after adding the isolated focal-loss component: **52 passed, 1 third-party deprecation warning, 23.56 seconds**. This combines the eight new focal-loss tests with the existing Stage 7–12 focused suite. The primary Stage 11 loss implementation and frozen model artifacts were not modified.

## 2026-12-24 continuation audit and verified-input recovery

### Task 6 — focal-loss comparison preparation

- The user explicitly approved a separate focal-loss comparison while keeping the frozen Stage 5/6 components unchanged. This comparison is isolated from the production Stage 11 class-weighted cross-entropy baseline.
- The existing focal-loss module and eight CPU unit tests were inspected on the connected Windows device. The tests cover gamma-zero equivalence to weighted cross-entropy, finite positive-gamma gradients, reduction modes, invalid gamma/weights, and target-range validation.
- The recovered experiment archive contains the exact train/validation input tensors and their manifest. The small uploaded verified-input bundle supplies the two missing label artifacts and the frozen Stage 5/6 checkpoints.
- Both checkpoint byte streams were independently SHA-256 checked against the approved hashes: Stage 5 9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712d406dcf02b; Stage 6 Candidate 09 / lambda_decorr=1.0 1c66f6f8d1a029266e5a637b5db4d6f49881988bf16462d2c3fbc09cd704ecbd. The two label artifact hashes also match the hashes recorded in the supplied manifest.
- The connected Windows machine currently has the matching input tensors under data/interim/stage6_trainval_only, but the checkpoint directory C:\NOVEL_IDS_runs\stage6 and the two label files are not yet present. A verified transfer ZIP has been prepared; actual training is not launched until the files are installed and re-hashed on the remote device.
- The connected machine has PyTorch CPU only and no CUDA device. The existing Stage 7–11 experiment runner is CUDA-specific. A CPU-compatible experimental runner is required; do not silently run the CUDA script or change the production classifier.

### Task 7 — held-out-family OOD development preparation

- The approved development protocol is one held-out attack family per source dataset, using development/train/validation data only. The source-test partitions remain closed.
- The earlier exploratory proxy used NSL_R2L and UNSW_Shellcode, but the frozen model had seen both during training. That result is explicitly not strict leave-class-out generalization. For continuity, these are the candidate families for the strict development rerun: exclude NSL_R2L from NSL-KDD classifier training and exclude UNSW_Shellcode from UNSW-NB15 classifier training; use their source-validation rows only as held-out positives. The held-out families must also be excluded from the corresponding source-training OOD reference and score-normalization fits.
- The held-out label counts in the recovered labels are sufficient to construct the development split: NSL-KDD R2L comprises native attack labels mapped by the approved taxonomy (validation support is available across the mapped family); UNSW Shellcode has 906 training and 220 validation rows. No new labels or test rows are introduced.
- The archive contains no completed strict held-out-family training result, no independent energy-only/Mahalanobis-only comparison table, and no saved held-out-family score vectors. The prior CIC-IDS2017 all-Unfamiliar diagnostic remains an external dataset-shift warning, not a substitute for this task.
- The OOD report must compare calibrated confidence, energy, class-conditional Mahalanobis, and the approved combined score. Report AUROC, AUPR, FPR@95TPR, known-class coverage, held-out-family rejection rate, known-class false rejection, and the final Uncertain/Unfamiliar decision breakdown. All score normalizers and thresholds are fitted from source training/known validation only; no test/unseen tuning is allowed.
- The connected Windows device has CPU-only PyTorch. The existing Stage 7–11 runner and Phase D LODO script require CUDA; neither is an acceptable CPU run path without a separate, tested CPU runner.

### Current execution boundary

No Task 6 focal-loss training or strict Task 7 held-out-family training was launched in this audit. The production Stage 11 baseline, Stage 5/6 source, approved checkpoints, thresholds, and source-test predictions remain unchanged. The next execution gate is installation and remote SHA-256 verification of the supplied checkpoint/label bundle, followed by a CPU-compatible experimental runner and a short CPU preflight/benchmark before the full development runs.

## 2026-12-24 CPU experiment-runner preparation

- Added scripts/run_task6_focal_comparison.py as an isolated copy of the approved Stage 7–11 experiment runner. It adds an experimental loss selector (weighted cross-entropy or class-weighted focal loss) and a CPU float32 path. The original Stage 7–11 runner and production Stage 11 classifier were not changed.
- Added scripts/run_task7_heldout_ood.py as a separate CPU-compatible development runner. It excludes one selected class from Stage 7–11 training and Stage 8 source-reference fitting, masks the held-out class logit, fits temperature on known validation only, fits Mahalanobis/energy normalizers on known training only, and reports confidence/energy/Mahalanobis/combined AUROC, AUPR, FPR@95TPR, 5%-known-FPR rejection rates, ROC points, coverage-accuracy, and final Uncertain/Unfamiliar error breakdown.
- The Task 7 runner supports separate development runs for NSL_R2L in NSL-KDD and UNSW_Shellcode in UNSW-NB15, matching the prior exploratory proxy choices while correcting the earlier limitation that the model had been trained with those classes. Stage 5/6 remain frozen, so this is specifically a Stage 7–11 leave-family-out development experiment, not an end-to-end leave-family-out retraining.
- Both new scripts passed Python 3.13 syntax compilation and CLI-help checks. The CPU AMP/no-op context and disabled CUDA GradScaler smoke check passed.
- A targeted verification run covering focal loss, OOD scoring, calibration, and Stage 12 passed: 18 passed, 1 third-party pytz deprecation warning, 19.34 seconds.
- The remote Windows device currently reports approximately 1.0 GiB free physical RAM and 32.19 GiB free on C:. The CPU runner requires at least 3 GiB free RAM at preflight and stops if free RAM falls below 2 GiB during training. No research training was launched under the current low-memory condition.
- The verified input bundle has not yet appeared in the Windows Downloads folder. After it is downloaded, the checkpoints and label files must be installed and their SHA-256 hashes rechecked before any training begins.


## 2026-12-24 verified experiment inputs

- The user-provided \`NOVEL_IDS_Task6_7_Verified_Inputs.zip\` was found in Downloads and passed ZIP CRC validation.
- Extracted the four required files to the experiment runner's expected locations. The Stage 5 checkpoint SHA-256 is \`9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712e406dcf02b\`; the frozen Stage 6 checkpoint SHA-256 is \`1c66f6f8d1a029266e5a637b5db4d6f49881988bf16462d2c3fbc09cd704ecbd\`. Both exactly match the transfer manifest and the constants in the experimental runners. NSL-KDD and UNSW-NB15 train/validation label files also match their manifest SHA-256 values.
- No checkpoint was modified. The input bundle itself remains in Downloads; extracted inputs are placed at the paths expected by the scripts.
- After extraction, free physical RAM was only 0.82 GiB. This remains below the runner's 3 GiB startup gate and 2 GiB runtime hard stop. Neither Task 6 nor Task 7 training was started.

