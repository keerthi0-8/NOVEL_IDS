"""Paired 4-configuration x 5-seed Stage 5B comparison.

Default invocation prints the experiment plan only. Add --run to train.
Only train/validation artifacts are read; test partitions are not opened.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import torch

from novel_ids_experimental.representation.dataset_adapter_v2 import SUPPORTED_ADAPTER_MODES
from novel_ids_experimental.representation.stage5_training_v2 import (
    Stage5ExperimentConfig,
    train_stage5_experiment,
)


RUN_ROOT = Path(r"C:\NOVEL_IDS_runs\step2_representation")
SEEDS = (42, 43, 44, 45, 46)


def free_ram_gb() -> float:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Could not query available physical memory.")
    return status.ullAvailPhys / (1024 ** 3)


def resource_gate(device: str) -> dict:
    free_ram = free_ram_gb()
    free_disk = shutil.disk_usage(RUN_ROOT.parent if RUN_ROOT.parent.exists() else Path("C:/")).free / (1024 ** 3)
    if free_ram < 2.0:
        raise RuntimeError(f"HARD STOP: only {free_ram:.2f} GiB free RAM (minimum 2 GiB).")
    if free_disk < 10.0:
        raise RuntimeError(f"HARD STOP: only {free_disk:.2f} GiB free disk (minimum 10 GiB).")
    gpu = {"available": torch.cuda.is_available(), "device": None, "free_vram_gib": None}
    if device == "cuda" and torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        gpu.update({
            "device": torch.cuda.get_device_name(0),
            "free_vram_gib": round(free_bytes / (1024 ** 3), 3),
            "total_vram_gib": round(total_bytes / (1024 ** 3), 3),
        })
        if free_bytes < 512 * 1024 ** 2:
            raise RuntimeError("HARD STOP: less than 512 MiB free GPU memory.")
    return {
        "free_ram_gib": round(free_ram, 3),
        "free_disk_gib": round(free_disk, 3),
        "gpu": gpu,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Actually train all 20 runs.")
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--validation-interval", type=int, default=500)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sub-batch-size", type=int, default=256)
    args = parser.parse_args()

    plan = {
        "configurations": list(SUPPORTED_ADAPTER_MODES),
        "seeds": list(SEEDS),
        "run_count": len(SUPPORTED_ADAPTER_MODES) * len(SEEDS),
        "max_steps_per_run": args.max_steps,
        "validation_interval": args.validation_interval,
        "batch_size_per_dataset": args.batch_size,
        "sub_batch_size": args.sub_batch_size,
        "selection_data": "active v2 train/validation only",
        "independent_test_access": False,
        "output_root": str(RUN_ROOT),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not args.run:
        print(json.dumps(plan, indent=2))
        print("PLAN ONLY. Add --run to begin training.")
        return

    resources = resource_gate(args.device)
    plan["resource_gate"] = resources
    plan["status"] = "running"
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    report_path = RUN_ROOT / "experiment_progress.json"
    results = {"plan": plan, "runs": [], "status": "running"}
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for mode in SUPPORTED_ADAPTER_MODES:
        for seed in SEEDS:
            experiment_name = f"{mode}/seed_{seed}"
            target_dir = RUN_ROOT / experiment_name
            if target_dir.exists() and any(target_dir.iterdir()):
                raise FileExistsError(
                    f"Refusing to overwrite existing experimental run: {target_dir}"
                )
            config = Stage5ExperimentConfig(
                adapter_mode=mode,
                seed=seed,
                max_steps=args.max_steps,
                validation_interval=args.validation_interval,
                batch_size_per_dataset=args.batch_size,
                sub_batch_size=args.sub_batch_size,
                device=args.device,
                mixed_precision=(args.device == "cuda"),
                runs_dir=RUN_ROOT,
                experiment_name=experiment_name,
            )
            record = {
                "adapter_mode": mode,
                "seed": seed,
                "status": "starting",
                "run_dir": str(target_dir),
            }
            results["runs"].append(record)
            report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            trainer = None
            try:
                trainer = train_stage5_experiment(config)
                # Recheck after train/validation arrays and model are resident.
                record["resource_gate_after_load"] = resource_gate(args.device)
                record["status"] = "training"
                report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                fit_result = trainer.fit()
                best_checkpoint = target_dir / "best.pt"
                selected_checkpoint = best_checkpoint if best_checkpoint.exists() else target_dir / "last.pt"
                trainer.load_checkpoint(selected_checkpoint)
                detailed = trainer.evaluate_validation_detailed()
                (target_dir / "validation_metrics.json").write_text(
                    json.dumps(detailed, indent=2), encoding="utf-8"
                )
                record["status"] = "complete"
                record["best_val_macro_f1"] = fit_result["best_val_macro_f1"]
                record["best_dataset_macro_f1"] = fit_result["best_dataset_macro_f1"]
                record["best_checkpoint_step"] = fit_result["best_checkpoint_step"]
                record["global_step"] = fit_result["global_step"]
                record["validation_metrics_path"] = str(target_dir / "validation_metrics.json")
                record["validation_metrics"] = {
                    name: {
                        key: value for key, value in detailed["datasets"][name].items()
                        if key != "per_class"
                    }
                    for name in detailed["datasets"]
                }
            except Exception as exc:
                record["status"] = "failed"
                record["error"] = repr(exc)
                results["status"] = "stopped_on_error"
                report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                raise
            finally:
                if trainer is not None:
                    del trainer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Paired-seed summary; all values are validation-only.
    summary = {}
    for mode in SUPPORTED_ADAPTER_MODES:
        completed = [
            run for run in results["runs"]
            if run["adapter_mode"] == mode and run["status"] == "complete"
        ]
        summary[mode] = {"completed_seeds": [run["seed"] for run in completed], "datasets": {}}
        for dataset_name in ("nsl_kdd", "unsw_nb15"):
            metrics = {}
            for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
                values = [
                    run["validation_metrics"][dataset_name][metric]
                    for run in completed
                ]
                if values:
                    import numpy as np
                    metrics[metric] = {
                        "mean": float(np.mean(values)),
                        "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                        "per_seed": values,
                    }
            summary[mode]["datasets"][dataset_name] = metrics
    baseline_by_seed = {
        run["seed"]: run for run in results["runs"]
        if run["adapter_mode"] == "shared_context" and run["status"] == "complete"
    }
    paired_deltas = {}
    for mode in SUPPORTED_ADAPTER_MODES:
        if mode == "shared_context":
            continue
        paired_deltas[mode] = {}
        for dataset_name in ("nsl_kdd", "unsw_nb15"):
            differences = []
            for run in results["runs"]:
                if run["adapter_mode"] != mode or run["status"] != "complete":
                    continue
                baseline = baseline_by_seed.get(run["seed"])
                if baseline is None:
                    continue
                candidate_score = run["validation_metrics"][dataset_name]["macro_f1"]
                baseline_score = baseline["validation_metrics"][dataset_name]["macro_f1"]
                differences.append(float(candidate_score - baseline_score))
            if differences:
                import numpy as np
                paired_deltas[mode][dataset_name] = {
                    "macro_f1_difference_vs_shared_context_mean": float(np.mean(differences)),
                    "sample_std": float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0,
                    "per_seed_difference": differences,
                }
    results["paired_seed_summary"] = summary
    results["paired_deltas_vs_existing_shared_context"] = paired_deltas
    results["status"] = "complete"
    results["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
