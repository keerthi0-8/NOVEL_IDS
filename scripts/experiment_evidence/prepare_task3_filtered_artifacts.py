from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from novel_ids.taxonomy.stage11 import load_taxonomy


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def slice_rows(value: Any, mask: np.ndarray, n: int) -> Any:
    if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n:
        return value[mask]
    if isinstance(value, dict):
        return {k: slice_rows(v, mask, n) for k, v in value.items()}
    if isinstance(value, list) and len(value) == n:
        return [v for v, keep in zip(value, mask) if keep]
    if isinstance(value, tuple) and len(value) == n:
        return tuple(v for v, keep in zip(value, mask) if keep)
    return value


def labels_from_artifact(artifact: dict, split: str) -> np.ndarray:
    block = artifact[split]
    if isinstance(block, dict) and "labels" in block:
        return np.asarray(block["labels"]).astype(str)
    raise ValueError(f"{split}: expected labels field")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare isolated leave-one-family-out Stage 5/6 artifacts.")
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--isolated-root", type=Path, required=True,
                    help="Separate populated Git worktree; source-root is never modified.")
    ap.add_argument("--dataset", choices=("nsl_kdd", "unsw_nb15"), required=True)
    ap.add_argument("--heldout-class", required=True)
    ap.add_argument("--output-manifest", type=Path, required=True)
    args = ap.parse_args()

    source = args.source_root.resolve()
    isolated = args.isolated_root.resolve()
    if source == isolated or not (isolated / "src" / "novel_ids").is_dir():
        raise ValueError("isolated-root must be a separate populated project worktree.")
    source_config_path = source / "config" / "datasets.yaml"
    if not source_config_path.is_file():
        raise FileNotFoundError(source_config_path)
    source_cfg = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
    source_datasets = source_cfg.get("datasets", source_cfg)
    taxonomy = load_taxonomy(source / "config" / "taxonomy_unified.yaml", purpose="training")
    if args.heldout_class not in taxonomy.classes:
        raise ValueError(f"Unknown taxonomy class: {args.heldout_class}")
    heldout_id = taxonomy.classes.index(args.heldout_class)

    processed_source = source / "data" / "processed" / "unified_representation"
    processed_target = isolated / "data" / "processed" / "unified_representation"
    stage6_source = source / "data" / "interim" / "stage6_trainval_only"
    stage6_target = isolated / "data" / "interim" / "stage6_trainval_only"
    processed_target.mkdir(parents=True, exist_ok=True)
    stage6_target.mkdir(parents=True, exist_ok=True)

    source_artifact_names = {Path(source_datasets[d]["unified_artifact"]).name
                             for d in ("nsl_kdd", "unsw_nb15")}
    for support_file in processed_source.iterdir():
        if support_file.is_file() and support_file.name not in source_artifact_names:
            shutil.copy2(support_file, processed_target / support_file.name)

    manifest = {
        "protocol": "Target family excluded from Stage 5 and Stage 6 train and validation artifacts.",
        "dataset": args.dataset, "heldout_class": args.heldout_class,
        "taxonomy_sha256": sha256(source / "config" / "taxonomy_unified.yaml"),
        "splits": {}, "files": {}
    }
    for support_file in processed_target.iterdir():
        if support_file.is_file():
            manifest["files"][str(support_file.relative_to(isolated))] = sha256(support_file)

    for dataset in ("nsl_kdd", "unsw_nb15"):
        configured = source_datasets[dataset].get("unified_artifact")
        if not configured:
            raise ValueError(f"{dataset}: config has no unified_artifact")
        unified_src = Path(configured)
        if not unified_src.is_absolute():
            unified_src = source / unified_src
        if not unified_src.is_file():
            raise FileNotFoundError(unified_src)
        artifact = joblib.load(unified_src)
        filtered_artifact = dict(artifact)
        counts = {}
        masks = {}
        for split in ("train", "validation"):
            labels = labels_from_artifact(artifact, split)
            mapped = np.asarray(taxonomy.map_labels(dataset, labels), dtype=np.int64)
            keep = (mapped != heldout_id) if dataset == args.dataset else np.ones(len(labels), dtype=bool)
            if not keep.any():
                raise ValueError(f"{dataset}/{split}: no rows remain after filtering")
            masks[split] = keep
            filtered_artifact[split] = slice_rows(artifact[split], keep, len(labels))
            counts[split] = {
                "source_rows": int(len(labels)), "retained_rows": int(keep.sum()),
                "excluded_rows": int((~keep).sum())
            }
        unified_dst = processed_target / f"{dataset}_unified_task3_filtered.joblib"
        joblib.dump(filtered_artifact, unified_dst, compress=0)
        manifest["splits"][dataset] = counts
        manifest["files"][str(unified_dst.relative_to(isolated))] = sha256(unified_dst)

        # Verify row identity before reusing the unified-artifact mask on Stage 6 arrays.
        stage6_label_src = stage6_source / f"{dataset}_labels.joblib"
        if not stage6_label_src.is_file():
            raise FileNotFoundError(stage6_label_src)
        stage6_label_obj = joblib.load(stage6_label_src)
        for split in ("train", "validation"):
            unified_labels = labels_from_artifact(artifact, split)
            stage6_labels = labels_from_artifact(stage6_label_obj, split)
            if not np.array_equal(unified_labels, stage6_labels):
                raise ValueError(f"{dataset}/{split}: Stage 5 and Stage 6 label order/content differ; refusing to apply a positional mask.")
            if len(stage6_labels) != len(masks[split]):
                raise ValueError(f"{dataset}/{split}: Stage 6 and unified artifact row counts differ.")

        # Stage 6's trainer consumes input arrays only; labels are filtered too so
        # the isolated train/validation artifacts remain auditable and row-aligned.
        for kind in ("inputs", "labels"):
            src = stage6_source / f"{dataset}_{kind}.joblib"
            if not src.is_file():
                raise FileNotFoundError(src)
            obj = stage6_label_obj if kind == "labels" else joblib.load(src)
            for split in ("train", "validation"):
                stage6_labels = labels_from_artifact(stage6_label_obj, split)
                obj[split] = slice_rows(obj[split], masks[split], len(stage6_labels))
            dst = stage6_target / src.name
            joblib.dump(obj, dst, compress=0)
            manifest["files"][str(dst.relative_to(isolated))] = sha256(dst)

    # Keep the checkpoint-protected datasets.yaml byte-for-byte unchanged.
    # The Task 3 trainer applies a runtime-only artifact-path override instead.
    isolated_cfg_path = isolated / "config" / "datasets.yaml"
    manifest["isolated_datasets_config_sha256"] = sha256(isolated_cfg_path)
    manifest["isolated_config_modified"] = False
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(args.output_manifest), "splits": manifest["splits"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
