from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


FAMILIES = (
    ("UNSW_Exploits", "unsw_nb15"),
    ("UNSW_Fuzzers", "unsw_nb15"),
    ("UNSW_Generic", "unsw_nb15"),
    ("UNSW_Analysis", "unsw_nb15"),
    ("UNSW_Backdoor", "unsw_nb15"),
    ("UNSW_Shellcode", "unsw_nb15"),
    ("NSL_R2L", "nsl_kdd"),
)
SEEDS = (42, 43, 44)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the 21 original-encoder Task 4 leave-one-family-out experiments.")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--settings-json", type=Path, required=True,
                    help="JSON exported from the first approved Backdoor run; all other settings are reused verbatim.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = args.project_root.resolve()
    runner = root / "scripts" / "run_task7_heldout_ood.py"
    if not runner.is_file():
        raise FileNotFoundError(f"Existing Task 7 runner not found: {runner}")
    settings = json.loads(args.settings_json.read_text(encoding="utf-8"))
    required = ("max_steps", "validation_interval", "lambda_coral",
                "batch_per_dataset", "device")
    missing = [key for key in required if key not in settings]
    if missing:
        raise ValueError(f"First Backdoor run settings missing keys: {missing}")
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "Task 4: original Stage 5/6 encoders; 7 families x seeds 42,43,44",
        "runner": str(runner), "settings_source": str(args.settings_json.resolve()),
        "settings": settings, "runs": []
    }

    for family, dataset in FAMILIES:
        for seed in SEEDS:
            run_dir = run_root / family / f"seed_{seed}"
            if run_dir.exists():
                raise FileExistsError(f"Refusing to overwrite existing run directory: {run_dir}")
            command = [
                args.python, str(runner),
                "--seed", str(seed),
                "--lambda-coral", str(settings["lambda_coral"]),
                "--max-steps", str(settings["max_steps"]),
                "--validation-interval", str(settings["validation_interval"]),
                "--run-dir", str(run_dir),
                "--batch-per-dataset", str(settings["batch_per_dataset"]),
                "--device", str(settings["device"]),
                "--head-mode", str(settings.get("head_mode", "unified")),
                "--loss-mode", str(settings.get("loss_mode", "cross_entropy")),
                "--ablation", str(settings.get("ablation", "full")),
                "--heldout-dataset", dataset,
                "--heldout-class", family,
            ]
            if settings.get("cache_root"):
                command.extend(["--cache-root", str(settings["cache_root"])])
            if settings.get("focal_gamma") is not None:
                command.extend(["--focal-gamma", str(settings["focal_gamma"])])
            entry = {
                "family": family, "dataset": dataset, "seed": seed,
                "encoder_version": "original", "run_dir": str(run_dir),
                "command": command
            }
            manifest["runs"].append(entry)
            print(("DRY_RUN " if args.dry_run else "START ") + json.dumps(entry), flush=True)
            if args.dry_run:
                continue
            run_dir.mkdir(parents=True, exist_ok=False)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root / "scripts") + os.pathsep + env.get("PYTHONPATH", "")
            with (run_dir / "console.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=root, env=env, stdout=log,
                                            stderr=subprocess.STDOUT, check=False)
            entry["exit_code"] = completed.returncode
            if completed.returncode != 0:
                manifest["stopped_after_failure"] = entry
                break
        if manifest.get("stopped_after_failure"):
            break

    out = run_root / "task4_matrix_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"MANIFEST {out}")
    return 1 if manifest.get("stopped_after_failure") else 0


if __name__ == "__main__":
    raise SystemExit(main())
