# NOVEL-IDS Task 5 — Final Three-Seed Experimental Report

Date: 25 December 2026
Scope: Task 5 comparison on seeds 42, 43, and 44. The same frozen Stage 5/6 references, two source datasets, unified 12-class taxonomy, and validation protocol were used across the three methods.

## 1. Experimental methods

- Alignment off: lambda_CORAL = 0; alignment disabled.
- Ordinary CORAL: lambda_CORAL = 0.05; unweighted/full-alignment mode.
- Compatibility-weighted CORAL: lambda_CORAL = 0.05; compatibility-weighted alignment mode.
- Seeds: 42, 43, 44.
- Sources: NSL-KDD and UNSW-NB15.
- Frozen Stage 5 SHA-256: 9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712e406dcf02b
- Frozen Stage 6 SHA-256: 1c66f6f8d1a029266e5a637b5db4d6f49881988bf16462d2c3fbc09cd704ecbd
- Best checkpoints selected by the same development validation Macro-F1 criterion; no independent test partition was used for selection.

## 2. Per-seed validation Macro-F1

| Seed | Alignment off | Compatibility-weighted CORAL | Ordinary CORAL |
|---:|---:|---:|---:|
| 42 | 0.73723568 | 0.72995713 | 0.72103540 |
| 43 | 0.74490667 | 0.73815801 | 0.74476398 |
| 44 | 0.73770014 | 0.73279229 | 0.71009325 |
| **Mean** | **0.73994750** | **0.73363581** | **0.72529754** |

## 3. Paired per-seed differences

Differences are calculated as ordinary CORAL minus the named reference method.

| Seed | Ordinary − alignment off | Ordinary − compatibility-weighted |
|---:|---:|---:|
| 42 | -0.01620028 | -0.00892173 |
| 43 | -0.00014269 | +0.00660597 |
| 44 | -0.02760689 | -0.02269904 |
| **Mean paired difference** | **-0.01464995** | **-0.00833827** |

Across these three seeds, alignment off has the highest descriptive mean Macro-F1. Compatibility-weighted CORAL is below alignment off by 0.00631169 on the three-seed mean. Ordinary CORAL is below alignment off by 0.01464995 and below compatibility-weighted CORAL by 0.00833827. These are descriptive results; no statistical-significance claim is made from three seeds.

## 4. Source-identity probe

The source-identity probes were completed for seeds 42, 43, and 44 using clean validation rows from matched attack families:

- Attack families: Normal, DoS, Probe_Recon.
- Per source and family: 500 probe-training rows and 500 disjoint probe-test rows.
- Total: 3,000 probe-training rows and 3,000 probe-test rows per seed.
- Probe: StandardScaler + LogisticRegression(C=1.0, max_iter=1000).
- Representations checked: pre-alignment Z_f and aligned shared representation A.
- Probe train/test validation-row overlap: zero.

Result: source-identification accuracy was 100% for Z_f and 100% for A for all three methods and all three seeds. Each of the three attack families also had 100% source-identification accuracy in the saved probe results. Thus, source identity remained fully identifiable in the tested shared representation; the alignment methods did not remove source identity under this diagnostic.

## 5. Reproducibility evidence

Ordinary CORAL training runs:
- Seed 42: seed42_retry1; best Macro-F1 0.72103540; best step 6,000.
- Seed 43: seed43_retry2; best Macro-F1 0.74476398; best step 4,500.
- Seed 44: seed44_retry1; best Macro-F1 0.71009325; best step 4,000.

Source-identity probe result files:
- source_identity_probe_seed42_retry1\source_identity_probe_results.json
- source_identity_probe_seed43_retry1\source_identity_probe_results.json
- source_identity_probe_seed44_retry2\source_identity_probe_results.json

Comparison reference runs:
- Alignment-off runs: C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0_seed42, ...seed43, ...seed44.
- Compatibility-weighted runs: C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed42, ...seed43, ...seed44.

Each ordinary-CORAL run has a RUN_COMPLETE marker, result.json, run_config.json, progress.log, best.pt, and last.pt. The Stage 5 and Stage 6 hashes match the frozen references above.

## 6. Completion statement and scope note

The three-seed Task 5 comparison and the requested source-identity diagnostic are complete and have been consolidated in this report. The five-seed extension involving seeds 45 and 46 is a separate supplementary sequence; it is not required to close the stated three-seed Task 5 matrix in this report and must not be mixed into these three-seed means.
