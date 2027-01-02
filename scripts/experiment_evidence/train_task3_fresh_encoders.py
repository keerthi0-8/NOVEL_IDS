from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

from novel_ids.representation.stage5_training import Stage5Config, Stage5Trainer
from novel_ids.residual.stage6_training import Stage6TrainingConfig, Stage6Trainer


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Train fresh Stage 5 then Stage 6 encoders from filtered Task 3 artifacts.")
    ap.add_argument("--stage5-run-dir", type=Path, required=True)
    ap.add_argument("--stage6-run-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--stage5-max-steps", type=int, default=10000)
    ap.add_argument("--stage6-max-steps", type=int, default=10000)
    ap.add_argument("--stage6-validation-interval", type=int, default=500)
    args = ap.parse_args()

    for path in (args.stage5_run_dir, args.stage6_run_dir):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; explicitly rerun with --device cpu.")

    # Runtime-only path override: preserve the frozen datasets.yaml hash while
    # loading the family-excluded unified artifacts created by Task 3 preparation.
    from novel_ids.onboarding import load_source_datasets
    project_root = Path(__file__).resolve().parents[2]
    filtered_dir = project_root / "data" / "processed" / "unified_representation"
    load_source_datasets.unified_artifact_path = (
        lambda config, dataset_name: filtered_dir / f"{dataset_name}_unified_task3_filtered.joblib"
    )

    stage5_log = args.stage5_run_dir.parent / f"{args.stage5_run_dir.name}.log"
    stage6_log = args.stage6_run_dir.parent / f"{args.stage6_run_dir.name}.log"
    stage5_log.parent.mkdir(parents=True, exist_ok=True)
    stage6_log.parent.mkdir(parents=True, exist_ok=True)
    s5_config = Stage5Config(
        seed=args.seed, device=args.device, max_steps=args.stage5_max_steps,
        runs_dir=args.stage5_run_dir.parent, experiment_name=args.stage5_run_dir.name,
        lambda_reconstruction=1.0, mixed_precision=(args.device == "cuda")
    )
    s5 = Stage5Trainer(s5_config)
    with stage5_log.open("w", encoding="utf-8") as log:
        tee_out, tee_err = Tee(sys.stdout, log), Tee(sys.stderr, log)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            s5.load_artifacts()
            s5.build_models()
            s5_result = s5.fit()
    s5_checkpoint = args.stage5_run_dir / "best.pt"
    if not s5_checkpoint.is_file():
        raise RuntimeError(f"Stage 5 did not create expected checkpoint: {s5_checkpoint}")
    s5_hash = sha256(s5_checkpoint)

    s6_config = Stage6TrainingConfig(
        residual_dim=128, lambda_red=1.0, variance_floor=1e-4,
        projection_mode="identity", seed=args.seed, device=args.device,
        max_steps=args.stage6_max_steps,
        validation_interval=args.stage6_validation_interval
    )
    with stage6_log.open("w", encoding="utf-8") as log:
        tee_out, tee_err = Tee(sys.stdout, log), Tee(sys.stderr, log)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            s6 = Stage6Trainer.from_project(
                stage5_snapshot=s5_checkpoint, expected_stage5_sha256=s5_hash,
                run_dir=args.stage6_run_dir, config=s6_config
            )
            s6_result = s6.fit()
    s6_checkpoint = args.stage6_run_dir / "best.pt"
    if not s6_checkpoint.is_file():
        raise RuntimeError(f"Stage 6 did not create expected checkpoint: {s6_checkpoint}")
    result = {
        "seed": args.seed, "device": args.device,
        "stage5": {"checkpoint": str(s5_checkpoint), "sha256": s5_hash,
                   "log": str(stage5_log), "training_result": s5_result},
        "stage6": {"checkpoint": str(s6_checkpoint), "sha256": sha256(s6_checkpoint),
                   "log": str(stage6_log), "training_result": s6_result},
        "protocol": "Fresh Stage 5 supervised training and fresh Stage 6 residual training from family-excluded train/validation artifacts."
    }
    result_path = args.stage6_run_dir / "task3_encoder_manifest.json"
    result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"manifest": str(result_path), "stage5_sha256": s5_hash,
                      "stage6_sha256": result["stage6"]["sha256"],
                      "stage5_log": str(stage5_log), "stage6_log": str(stage6_log)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
