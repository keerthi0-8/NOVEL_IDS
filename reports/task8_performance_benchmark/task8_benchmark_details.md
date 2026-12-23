# Task 8 benchmark details

## Benchmark conditions

- Repository: currently opened `NOVEL_IDS-Pranathi` workspace.
- Permitted validation example located: `docs/examples/inference_validation_input.csv` (12 rows, raw NSL-KDD validation features, no labels). It was not run because the frozen inference model and its preprocessing dependencies are unavailable.
- No test partitions or source-test artifacts were opened.
- No synthetic substitute model was used. Synthetic timing would not measure NOVEL-IDS and would be misleading.
- No checkpoint, preprocessing artifact, existing report, or experiment output was modified.

## Hardware and software discovery

| Item | Observed value | Method / limitation |
|---|---|---|
| CPU | 13th Gen Intel(R) Core(TM) i7-1355U | Read from local processor registry; 12 logical CPUs reported by Python. |
| RAM | 16,849,256,448 bytes (about 15.7 GiB) | `psutil.virtual_memory().total`; point-in-time environment value. |
| Operating system | Windows 11, build 10.0.26300 | Python `platform.platform()`. |
| Python | 3.13.2 | `python --version`. |
| PyTorch | 2.10.0+cpu | Runtime import. |
| CUDA availability | No | `torch.cuda.is_available()` returned false. |
| CUDA version | None | `torch.version.cuda` returned `None`. |
| GPU / VRAM | NOT AVAILABLE | No CUDA device reported; WMI video-controller query was access denied. |

## Model and benchmark availability

The documented API model is the frozen Stage 5 dual encoder, Stage 6 residual branches, Stage 7 adaptive fusion, Stage 8 selective alignment, Stage 9 unified representation, Stage 10 Transformer, and Stage 11 classifier/OOD components, followed by Stage 12 decision policy. The API performs source-schema preprocessing before batched inference and routes unseen data through both frozen source branches.

Required model files were absent at their documented locations:

- `C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed43\best.pt`
- `C:\NOVEL_IDS_runs\stage6\stage5_input_snapshot\best.pt`
- `C:\NOVEL_IDS_runs\stage6\accepted_candidate09_lambda1_seed42\best.pt`

The repository-local `data/` directory was absent, including source preprocessors, feature registry artifacts, and train/validation input artifacts. The API’s loader validates expected hashes and requires these files. No alternate checkpoint or preprocessing state was substituted.

Therefore model loading, parameter count, checkpoint size, preprocessing artifact size, preprocessing latency, inference latency, end-to-end latency, warm-up, and batch throughput could not be measured. Batch sizes 1, 16, 32, 64, and 128 were not run.

## Memory and training time

Host RAM total and point-in-time available RAM were observable. The recorded Python inspection process RSS is not a model memory measurement and is labeled accordingly. Peak inference RAM and model/GPU memory are unavailable because no inference ran.

An existing `PROGRESS.md` entry records a Stage7–11 seed42, lambda=1.0 training run: 9,000 steps, elapsed 886.85 seconds, 0.09854 seconds/step, peak GPU allocation 471.3 MiB. This is historical, configuration-specific training evidence, not the current machine’s inference performance. No training was started for Task 8.

## Reproduction once frozen artifacts are available

Use the repository API (`load_model`, `onboard_csv`, `predict_csv`) on `docs/examples/inference_validation_input.csv`, device `cpu` for the current CPU-only runtime. Time onboarding separately from prediction; warm up with the loaded model, then repeat each batch size and retain row-level timing samples for median and P95. Record process peak RSS and PyTorch peak CUDA allocation when a CUDA runtime is available. Keep the CSV label-free and use only this permitted validation example. Those actions were not possible in this environment because model and preprocessing dependencies are absent.
