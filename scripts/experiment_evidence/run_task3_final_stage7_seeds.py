from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Task 3 final Stage 7-11 seeds with the freshly trained held-out encoder.")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--settings-json", type=Path, required=True,
                    help="Settings exported from the first Task 3 Backdoor seed-42 run.")
    ap.add_argument("--stage5-checkpoint", type=Path, required=True)
    ap.add_argument("--stage6-checkpoint", type=Path, required=True)
    ap.add_argument("--stage5-sha256", required=True)
    ap.add_argument("--stage6-sha256", required=True)
    ap.add_argument("--heldout-dataset", choices=("nsl_kdd", "unsw_nb15"), required=True)
    ap.add_argument("--heldout-class", required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=(43, 44))
    ap.add_argument("--cache-root", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = args.project_root.resolve()
    runner = root / "scripts" / "run_task7_heldout_ood_zut.py"
    if not runner.is_file():
        raise FileNotFoundError(runner)
    settings = json.loads(args.settings_json.read_text(encoding="utf-8"))
    required = ("max_steps", "validation_interval", "lambda_coral", "batch_per_dataset", "device")
    missing = [key for key in required if key not in settings]
    if missing:
        raise ValueError(f"First Task 3 run settings missing keys: {missing}")
    for checkpoint, expected, label in (
        (args.stage5_checkpoint, args.stage5_sha256, "Stage 5"),
        (args.stage6_checkpoint, args.stage6_sha256, "Stage 6"),
    ):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        import hashlib
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual.lower() != expected.lower():
            raise ValueError(f"{label} checkpoint SHA-256 mismatch: expected {expected}, got {actual}")

    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "Task 3 final Stage 7-11 runs; family excluded from Stage 5/6 training and validation",
        "heldout_dataset": args.heldout_dataset, "heldout_class": args.heldout_class,
        "encoder_version": "new_leave_one_family_out",
        "stage5_checkpoint": str(args.stage5_checkpoint.resolve()),
        "stage5_sha256": args.stage5_sha256.lower(),
        "stage6_checkpoint": str(args.stage6_checkpoint.resolve()),
        "stage6_sha256": args.stage6_sha256.lower(),
        "settings_source": str(args.settings_json.resolve()), "settings": settings,
        "runs": []
    }
    for seed in args.seeds:
        run_dir = run_root / f"seed_{seed}"
        if run_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing run directory: {run_dir}")
        command = [
            args.python, str(runner),
            "--seed", str(seed),
            "--max-steps", str(settings["max_steps"]),
            "--validation-interval", str(settings["validation_interval"]),
            "--lambda-coral", str(settings["lambda_coral"]),
            "--batch-per-dataset", str(settings["batch_per_dataset"]),
            "--device", str(settings["device"]),
            "--head-mode", str(settings.get("head_mode", "unified")),
            "--loss-mode", str(settings.get("loss_mode", "cross_entropy")),
            "--ablation", str(settings.get("ablation", "full")),
            "--run-dir", str(run_dir),
            "--heldout-dataset", args.heldout_dataset,
            "--heldout-class", args.heldout_class,
            "--stage5-checkpoint", str(args.stage5_checkpoint.resolve()),
            "--stage6-checkpoint", str(args.stage6_checkpoint.resolve()),
            "--stage5-sha256", args.stage5_sha256.lower(),
            "--stage6-sha256", args.stage6_sha256.lower(),
        ]
        if settings.get("focal_gamma") is not None:
            command.extend(["--focal-gamma", str(settings["focal_gamma"])])
        cache_root = args.cache_root or (Path(settings["cache_root"]) if settings.get("cache_root") else None)
        if cache_root:
            command.extend(["--cache-root", str(cache_root.resolve())])
        entry = {"seed": seed, "run_dir": str(run_dir), "command": command}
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

    out = run_root / "task3_final_seed_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"MANIFEST {out}")
    return 1 if manifest.get("stopped_after_failure") else 0


if __name__ == "__main__":
    raise SystemExit(main())
