from __future__ import annotations
import argparse, json
from pathlib import Path

KEYS = ("max_steps", "validation_interval", "lambda_coral", "batch_per_dataset",
        "device", "head_mode", "loss_mode", "focal_gamma", "ablation")

def main() -> int:
    ap = argparse.ArgumentParser(description="Export exact Task 7 run settings for Task 4 reuse.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cache-root", type=Path, default=None)
    args = ap.parse_args()
    config_path = args.run_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"First run configuration not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    missing = [key for key in KEYS[:5] if key not in config]
    if missing:
        raise ValueError(f"First run config missing required fields: {missing}")
    settings = {key: config[key] for key in KEYS if key in config}
    if args.cache_root:
        settings["cache_root"] = str(args.cache_root.resolve())
    settings["source_run_dir"] = str(args.run_dir.resolve())
    settings["source_run_config"] = str(config_path.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(json.dumps(settings, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
