# Task 8 — performance benchmark (V2)

Status: COMPLETE for four completed, deployment-relevant model families. This is a runtime benchmark, not an accuracy comparison.

## Hardware and software
- CPU: 13th Gen Intel Core i7-13700HX; RAM: 15.7 GiB.
- GPU present: NVIDIA GeForce RTX 3050 Laptop GPU, 6 GiB; not used. CPU was used for every model because HGB is CPU-only and the comparison requires one common device.
- Python 3.13.2; PyTorch 2.11.0+cu128; scikit-learn 1.9.1; pandas 3.1.1; NumPy 2.5.5; two CPU threads.

## Fixed benchmark protocol
- Input: C:\NOVEL_IDS_runs\TASK8_PERFORMANCE_BENCHMARK_20261224_V2\CIC_TASK8_BENCHMARK_INPUT_5000.csv (5,000 rows).
- Source SHA256: c09ea58714d4da9c317409d2f0c10ce061b285cd2c32534a41d6409b1720189c
- Sample SHA256: f8b4a7e81d8598fd81f1beeda8835c3ab88d763f831c6dbd1b20eb4dbe8cdd29
- Same exact 5,000-row CIC-IDS2017 development CSV for all four models; same CPU; batch size 512.
- One warm-up run per model, then five timed end-to-end runs. Single-row onboarding plus prediction was also timed five times.
- End-to-end timing includes onboarding/preprocessing and prediction. The full NOVEL-IDS prediction phase includes its per-chunk feature transformation.
- CIC feature mapping remains candidate/not approved. These are runtime measurements only; they do not validate accuracy or approve the CIC mapping.
- No independent test partition was loaded.

## Results
### HGB_common5_seed43
- Model load: 0.1917s; model file: 2,877,080 bytes; deployable bundle: 2,877,080 bytes.
- Preprocessing median: 0.7062s; prediction median: 0.3899s.
- End-to-end median: 1.0644s; throughput: 4697.4 rows/s.
- Single-row end-to-end latency median: 554.670ms.
- Peak inference RSS: 686.2 MiB (baseline 651.4 MiB; increase 34.8 MiB).
- Model-load peak RSS: 639.8 MiB (baseline 638.7 MiB; increase 1.1 MiB).
- Recorded training time: 89.4 seconds.

### MLP_common5_seed43
- Model load: 0.0057s; model file: 384,101 bytes; deployable bundle: 385,364 bytes.
- Preprocessing median: 0.6291s; prediction median: 0.0103s.
- End-to-end median: 0.6421s; throughput: 7786.8 rows/s.
- Single-row end-to-end latency median: 517.145ms.
- Peak inference RSS: 701.7 MiB (baseline 667.2 MiB; increase 34.5 MiB).
- Model-load peak RSS: 651.4 MiB (baseline 649.6 MiB; increase 1.7 MiB).
- Recorded training time: not preserved in source artifacts seconds.

### MLP_all78_seed43
- Model load: 0.0030s; model file: 622,821 bytes; deployable bundle: 624,165 bytes.
- Preprocessing median: 0.6158s; prediction median: 0.0131s.
- End-to-end median: 0.6292s; throughput: 7946.7 rows/s.
- Single-row end-to-end latency median: 486.311ms.
- Peak inference RSS: 707.4 MiB (baseline 679.5 MiB; increase 27.9 MiB).
- Model-load peak RSS: 675.6 MiB (baseline 674.5 MiB; increase 1.1 MiB).
- Recorded training time: 14.012147399946116 seconds.

### NOVEL_IDS_full_seed43
- Model load: 33.3384s; model file: 1,492,840 bytes; deployable bundle: 24,362,066 bytes.
- Preprocessing median: 0.4575s; prediction median: 16.1081s.
- End-to-end median: 16.5656s; throughput: 301.8 rows/s.
- Single-row end-to-end latency median: 645.272ms.
- Peak inference RSS: 2081.6 MiB (baseline 2045.5 MiB; increase 36.1 MiB).
- Model-load peak RSS: 1445.3 MiB (baseline 686.7 MiB; increase 758.6 MiB).
- Recorded training time: 790.6356408 seconds.

## Training-time provenance
- HGB common5 seed43: 89.4 seconds from the saved Task3 stdout log.
- MLP common5 seed43: exact elapsed time not preserved; deliberately left unreported.
- MLP all78 seed43: 14.0121 seconds from the saved Task3 metrics file.
- Full NOVEL-IDS seed43: 790.6356 seconds for Stage7–11 from the saved result file. Stage5 and Stage6 were trained separately; their times are not included in this figure.

## Preprocessing artifact notes
- All-78 MLP categorical encoder was reconstructed from source training data only in 1.275s because the optional baseline encoder bundle was not produced by the recovery run.
- Encoder artifacts were loaded in 0.0032s. Their sizes are included in the MLP deployable-bundle byte counts.
- The HGB joblib contains its model and common-feature encoder.

## Excluded incomplete model
Not benchmarked: progress log stops at step 1,500 of 20,000; this is an incomplete shared_only ablation checkpoint, not a completed Task3 baseline.

## Interpretation
- Among these four CPU runs, the MLP baselines have the highest measured throughput; the full NOVEL-IDS pipeline has the longest end-to-end time because it executes the complete representation and inference pipeline.
- Runtime alone does not establish which model is preferable. Accuracy, unknown-attack rejection, and deployment requirements must be considered separately.

## Artifacts
- TASK8_PERFORMANCE_BENCHMARK_RESULTS_V2.json
- TASK8_PERFORMANCE_BENCHMARK_SUMMARY_V2.csv
- CIC_TASK8_BENCHMARK_INPUT_5000.csv
- encoder_common5_recovered.joblib
- encoder_all78_recovered.joblib
- This report
