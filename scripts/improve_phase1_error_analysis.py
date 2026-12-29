from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from resource_guard import atomic_json_write, preflight

OUT = Path(r"C:\NOVEL_IDS_runs\improve_20261223")
PHASE = OUT / "phase1"
INPUT = ROOT / "data" / "interim" / "stage6_trainval_only"
TAXONOMY = ROOT / "config" / "taxonomy_unified.yaml"
VALIDATION = Path(r"C:\NOVEL_IDS_runs\phaseE_validation_repro_20261126\validation_distributions.npz")
LOG = PHASE / "error_analysis.log"
WEAK = ("UNSW_Analysis", "UNSW_Backdoor", "UNSW_Worms", "UNSW_Shellcode", "NSL_U2R", "NSL_R2L")


def main():
    preflight(LOG, disk_path="C:\\", min_start_ram_gib=2.5, min_disk_gib=10.0, max_gpu_used_gib=5.5)
    taxonomy = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    classes = list(taxonomy["classes"])
    maps = {ds: {x["original_label"]: x["unified_class"] for x in e["mappings"]}
            for ds, e in taxonomy["datasets"].items()}
    npz = np.load(VALIDATION, allow_pickle=False)
    output = {}
    all_pairs = []
    for ds in ("nsl_kdd", "unsw_nb15"):
        obj = joblib.load(INPUT / f"{ds}_labels.joblib")
        y = np.asarray([classes.index(maps[ds][str(x)]) for x in obj["validation"]["labels"]], dtype=np.int64)
        pred = np.asarray(npz[f"{ds}_probabilities"], dtype=np.float32).argmax(1).astype(np.int64)
        far = np.load(PHASE / "features" / ds / "validation" / "far_subset_indices.npy", allow_pickle=False)
        per_class = {}
        for subset_name, idx in (("full", np.arange(len(y))), ("far", far)):
            p, r, f, support = precision_recall_fscore_support(
                y[idx], pred[idx], labels=np.arange(len(classes)), zero_division=0,
            )
            per_class[subset_name] = {
                classes[c]: {"precision": float(p[c]), "recall": float(r[c]),
                             "f1": float(f[c]), "support": int(support[c])}
                for c in range(len(classes)) if support[c] > 0
            }
        cm = confusion_matrix(y, pred, labels=np.arange(len(classes)))
        pairs = []
        for actual in range(len(classes)):
            for predicted in range(len(classes)):
                if actual != predicted and cm[actual, predicted] > 0:
                    pairs.append({"actual": classes[actual], "predicted_as": classes[predicted],
                                  "count": int(cm[actual, predicted])})
        pairs.sort(key=lambda x: (-x["count"], x["actual"], x["predicted_as"]))
        weak_pairs = {
            name: [x for x in pairs if x["actual"] == name][:8]
            for name in WEAK if name in classes
        }
        output[ds] = {
            "per_class_full_and_far": per_class,
            "top_20_confusion_pairs": pairs[:20],
            "weak_class_confusion_pairs": weak_pairs,
        }
        all_pairs.extend([{"dataset": ds, **x} for x in pairs])
    all_pairs.sort(key=lambda x: (-x["count"], x["dataset"], x["actual"], x["predicted_as"]))
    report = {
        "source": "saved primary validation probabilities and stage6_trainval_only validation labels",
        "test_data_used": False,
        "datasets": output,
        "top_30_wrong_prediction_pairs_pooled_for_diagnostics_only": all_pairs[:30],
    }
    atomic_json_write(report, PHASE / "phase1_error_analysis.json")
    print("PHASE1_ERROR_ANALYSIS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
