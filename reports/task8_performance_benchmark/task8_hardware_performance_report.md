# Task 8: NOVEL-IDS performance benchmark report

## Summary

The runtime environment was inventoried, but NOVEL-IDS could not be loaded: the hash-pinned primary and Stage 5/6 checkpoints and the repository-local preprocessing/data directory are absent. Consequently, no model inference latency, preprocessing latency, throughput, model size, or peak inference memory result is claimed. The repository’s permitted 12-row source-validation example was identified but not processed. No test data was accessed.

## Hardware and software

- CPU: 13th Gen Intel(R) Core(TM) i7-1355U (12 logical CPUs).
- Total RAM: 16,849,256,448 bytes (about 15.7 GiB); point-in-time available RAM was 2,683,977,728 bytes.
- Operating system: Windows 11, build 10.0.26300.
- Python: 3.13.2.
- PyTorch: 2.10.0+cpu.
- CUDA: unavailable (`torch.cuda.is_available()` false; CUDA version None).
- GPU and VRAM: unavailable in this runtime.

## Model and artifacts

The documented inference pipeline includes Stage 5 dual encoder, Stage 6 residual branches, Stage 7 adaptive fusion, Stage 8 selective alignment, Stage 9 unified representation, Stage 10 Transformer, Stage 11 classification/OOD, and Stage 12 decision policy. Parameter count and model loading time are unavailable because the frozen checkpoint is absent. Checkpoint size and preprocessing artifact size are also unavailable.

The API requires the primary checkpoint, hash-verified Stage 5/6 checkpoints, and fitted preprocessing/feature-registry artifacts under `data/processed/...`. Those inputs were not present. The complete missing-path and reproduction notes are in `task8_benchmark_details.md`.

## Latency and throughput

| Measure | Result |
|---|---|
| Preprocessing time | NOT AVAILABLE |
| Model inference time | NOT AVAILABLE |
| Total inference time | NOT AVAILABLE |
| Average / median / P95 latency | NOT AVAILABLE |
| Model loading time | NOT AVAILABLE |
| Throughput at batch sizes 1, 16, 32, 64, 128 | NOT RUN |

No warm-up was possible because no model loaded. These fields are explicitly unavailable in the CSV files rather than filled with synthetic timing values.

## Memory and training time

Total host RAM was measured. Point-in-time available RAM and the Python inspection process RSS are included in `task8_memory_and_model_size.csv`, clearly marked as not inference measurements. Peak inference process RAM and model/GPU footprint are unavailable.

Existing training evidence is available in `PROGRESS.md`: a Stage7–11 seed42 lambda=1.0 run completed 9,000 steps in 886.85 seconds (0.09854 seconds/step) with 471.3 MiB peak GPU allocation. This historical run-specific figure is not a Task 8 training run or an inference benchmark. No training was performed.

## Validation and limitations

All five requested deliverables exist and their CSV files were checked for readability. No benchmark process, training process, or test evaluation was run. Existing checkpoints and preprocessing artifacts were not modified; no existing reports or experiment outputs were overwritten. Git status is limited to new files under `reports/` from current uncommitted report work.

Task 8 is **partially complete**: hardware/software and historical training evidence are recorded, but model latency, batch throughput, model size, and peak inference memory require the frozen model and preprocessing artifacts, which are missing from this environment.

## Files

- `reports/task8_performance_benchmark/task8_hardware_performance_report.md`
- `reports/task8_performance_benchmark/task8_latency_results.csv`
- `reports/task8_performance_benchmark/task8_batch_throughput.csv`
- `reports/task8_performance_benchmark/task8_memory_and_model_size.csv`
- `reports/task8_performance_benchmark/task8_benchmark_details.md`
