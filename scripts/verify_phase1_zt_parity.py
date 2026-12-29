from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from resource_guard import atomic_json_write, preflight
from novel_ids.classification.stage11 import Stage11Classifier

OUT = Path(r"C:\NOVEL_IDS_runs\improve_20261223")
PHASE = OUT / "phase1"
LOG = PHASE / "zt_parity.log"
PRIMARY = Path(r"C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed43\best.pt")
CONFIG = Path(r"C:\NOVEL_IDS_runs\phaseA_primary_seed43_final_retry2\primary_frozen_config.json")
VALIDATION = Path(r"C:\NOVEL_IDS_runs\phaseE_validation_repro_20261126\validation_distributions.npz")
TAXONOMY = ROOT / "config" / "taxonomy_unified.yaml"
TEMPERATURE = None
BATCH = 4096


def main():
    preflight(LOG, disk_path="C:\\", min_start_ram_gib=2.5, min_disk_gib=10.0, max_gpu_used_gib=5.5)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    temperature = float(cfg["temperature"])
    taxonomy = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    classes = list(taxonomy["classes"])
    checkpoint = torch.load(PRIMARY, map_location="cpu", weights_only=False)
    classifier = Stage11Classifier(
        len(classes), class_weights=torch.tensor(cfg["class_weights"], dtype=torch.float32),
    )
    classifier.load_state_dict(checkpoint["classifier"], strict=True)
    classifier.eval()
    del checkpoint

    stored = np.load(VALIDATION, allow_pickle=False)
    results = {}
    for ds in ("nsl_kdd", "unsw_nb15"):
        z_path = PHASE / "features" / ds / "validation" / "Z_t.npy"
        z_t = np.load(z_path, mmap_mode="r")
        target = np.asarray(stored[f"{ds}_probabilities"], dtype=np.float32)
        if len(z_t) != len(target):
            raise RuntimeError(f"{ds}: Z_t/probability row count mismatch")
        predicted = np.empty_like(target)
        for start in range(0, len(z_t), BATCH):
            end = min(len(z_t), start + BATCH)
            x = torch.from_numpy(np.asarray(z_t[start:end], dtype=np.float32).copy())
            with torch.no_grad():
                logits = classifier(x)
                probs = torch.softmax(logits / temperature, dim=1)
            predicted[start:end] = probs.numpy()
        diff = np.abs(predicted - target)
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        p99_abs = float(np.quantile(diff, 0.99))
        pred_match = bool(np.array_equal(predicted.argmax(1), stored[f"{ds}_predictions"]))
        results[ds] = {
            "rows": int(len(z_t)), "max_abs_probability_difference": max_abs,
            "mean_abs_probability_difference": mean_abs, "p99_abs_probability_difference": p99_abs,
            "argmax_predictions_match": pred_match, "tolerance": 1e-4,
            "pass": bool(max_abs <= 1e-4 and pred_match),
        }
        print(f"{ds}: max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} p99={p99_abs:.9g} argmax_match={pred_match}", flush=True)
    passed = all(x["pass"] for x in results.values())
    report = {
        "primary_checkpoint_sha256": cfg["selected_checkpoint_sha256"],
        "temperature": temperature,
        "validation_probability_source": str(VALIDATION),
        "results": results,
        "overall_pass": passed,
        "phase2_cache_authorized": passed,
    }
    atomic_json_write(report, PHASE / "zt_parity_report.json")
    if not passed:
        raise SystemExit("Z_t parity failed; do not use the cached features for Phase 2.")
    print("Z_T_PARITY_PASS", flush=True)


if __name__ == "__main__":
    main()
