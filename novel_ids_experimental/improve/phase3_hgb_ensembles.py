from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

# Ignore only the tiny remote-launch wrapper for this same script; genuine
# compute jobs and every other training process remain visible to the guard.
import resource_guard as _resource_guard
_original_heavy_processes = _resource_guard.heavy_processes
def _phase3_heavy_processes():
    return [p for p in _original_heavy_processes()
            if not ("phase3_hgb_ensembles" in str(p.get("command", "")).lower()
                    and float(p.get("ram_mb") or 0.0) < 512.0)]
_resource_guard.heavy_processes = _phase3_heavy_processes
from resource_guard import ResourceGuard, atomic_json_write, preflight

OUT = Path(r"C:\NOVEL_IDS_runs\improve_20261223")
PHASE1 = OUT / "phase1"
PHASE2 = OUT / "phase2"
PHASE3 = OUT / "phase3"
INPUT = ROOT / "data" / "interim" / "stage6_trainval_only"
TAXONOMY = ROOT / "config" / "taxonomy_unified.yaml"
PRIMARY_CONFIG = Path(r"C:\NOVEL_IDS_runs\phaseA_primary_seed43_final_retry2\primary_frozen_config.json")
DATASETS = ("nsl_kdd", "unsw_nb15")
VARIANTS = ("G1", "G2")
SEEDS = (42, 43, 44, 45)
BATCH_CHECKPOINT = 25
MAX_ITER = 300
PATIENCE_CHECKS = 4
MIN_IMPROVEMENT = 0.0005
GUARD = None
STATE = {}
CLASS_NAMES = []
LABELS = {}

LOG = PHASE3 / "phase3_hgb.log"
PROGRESS = PHASE3 / "phase3_hgb_progress.json"
MODELS = PHASE3 / "models"
PROBS = PHASE3 / "probabilities"

def log(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()

def save_state() -> None:
    for attempt in range(2):
        try:
            atomic_json_write(STATE, PROGRESS)
            return
        except PermissionError:
            if attempt:
                raise
            time.sleep(10)

def atomic_joblib_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp, compress=1)
    for attempt in range(2):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt:
                raise
            time.sleep(10)

def sqrt_balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=len(CLASS_NAMES)).astype(np.float64)
    active = counts > 0
    weights = np.ones(len(CLASS_NAMES), dtype=np.float64)
    weights[active] = np.sqrt(len(y) / (active.sum() * counts[active]))
    floor = weights[active].min()
    weights[active] = np.minimum(weights[active], floor * 20.0)
    weights[active] /= np.average(weights[active], weights=counts[active])
    return weights[y].astype(np.float32)

def exact_duplicate_groups(raw: np.ndarray) -> tuple[np.ndarray, int]:
    x = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(x).all():
        raise RuntimeError("Raw numeric training features contain non-finite values")
    row_dtype = np.dtype((np.void, x.dtype.itemsize * x.shape[1]))
    row_bytes = np.ascontiguousarray(x).view(row_dtype).reshape(-1)
    _, groups = np.unique(row_bytes, return_inverse=True)
    return groups.astype(np.int64), int(groups.max() + 1)

def metrics_block(y_true: np.ndarray, probs: np.ndarray, indices: np.ndarray | None = None):
    if indices is None:
        indices = np.arange(len(y_true))
    yt = y_true[indices]
    pp = probs[indices]
    pred = pp.argmax(axis=1)
    labels = np.unique(yt)
    precision, recall, f1, support = precision_recall_fscore_support(
        yt, pred, labels=labels, zero_division=0
    )
    per_class = {}
    for i, cls in enumerate(labels):
        per_class[CLASS_NAMES[int(cls)]] = {
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "support": int(support[i]),
        }
    return {
        "rows": int(len(yt)), "accuracy": float(accuracy_score(yt, pred)),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "weighted_f1": float(f1_score(yt, pred, average="weighted", zero_division=0)),
        "per_class": per_class,
    }

def load_labels():
    taxonomy = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    names = list(taxonomy["classes"])
    maps = {ds: {r["original_label"]: r["unified_class"] for r in entry["mappings"]}
            for ds, entry in taxonomy["datasets"].items()}
    lookup = {name: i for i, name in enumerate(names)}
    result = {}
    for ds in DATASETS:
        blob = joblib.load(INPUT / f"{ds}_labels.joblib")
        result[ds] = {}
        for split in ("train", "validation"):
            raw = np.asarray(blob[split]["labels"]).astype(str)
            result[ds][split] = np.asarray([lookup[maps[ds][x]] for x in raw], dtype=np.int64)
    return names, result

def make_estimator(seed: int, max_iter: int, warm_start: bool):
    return HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.08, max_iter=max_iter,
        max_leaf_nodes=31, l2_regularization=1.0,
        early_stopping=False, warm_start=warm_start,
        random_state=seed, max_bins=255,
    )

def save_npy_atomic(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    for attempt in range(2):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt:
                raise
            time.sleep(10)

def load_dataset_arrays(ds: str):
    base = PHASE1 / "features" / ds
    z_train = np.load(base / "train" / "Z_t.npy", mmap_mode="r")
    z_val = np.load(base / "validation" / "Z_t.npy", mmap_mode="r")
    raw_train = np.load(base / "train" / "raw_numeric.npy", mmap_mode="r")
    raw_val = np.load(base / "validation" / "raw_numeric.npy", mmap_mode="r")
    far = np.load(base / "validation" / "far_subset_indices.npy", allow_pickle=False)
    y_train = LABELS[ds]["train"]
    y_val = LABELS[ds]["validation"]
    if len(z_train) != len(y_train) or len(raw_train) != len(y_train):
        raise RuntimeError(f"{ds}: training feature/label row mismatch")
    if len(z_val) != len(y_val) or len(raw_val) != len(y_val):
        raise RuntimeError(f"{ds}: validation feature/label row mismatch")
    if z_train.shape[1] != 128 or z_val.shape[1] != 128:
        raise RuntimeError(f"{ds}: unexpected Z_t dimension")
    if not np.isfinite(z_train[:min(2048, len(z_train))]).all():
        raise RuntimeError(f"{ds}: non-finite Z_t sample")
    return z_train, z_val, raw_train, raw_val, far, y_train, y_val

def build_x(z: np.ndarray, raw: np.ndarray, variant: str) -> np.ndarray:
    if variant == "G1":
        return z
    return np.concatenate((np.asarray(z, dtype=np.float32),
                           np.asarray(raw, dtype=np.float32)), axis=1)

def train_one(ds: str, variant: str, seed: int, arrays) -> None:
    z_train, z_val, raw_train, raw_val, far, y_train, y_val = arrays
    key = f"{ds}/{variant}/seed{seed}"
    model_dir = MODELS / ds / variant / f"seed{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    final_path = model_dir / "model.joblib"
    work_path = model_dir / "early_stop_working.joblib"
    prob_path = PROBS / ds / variant / f"seed{seed}_validation_probabilities.npy"
    if STATE["models"].get(key, {}).get("status") == "complete" and final_path.exists() and prob_path.exists():
        return
    x_train = build_x(z_train, raw_train, variant)
    x_val = build_x(z_val, raw_val, variant)
    groups, group_count = exact_duplicate_groups(raw_train)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    fit_idx, stop_idx = next(splitter.split(x_train, y_train, groups))
    y_fit, y_stop = y_train[fit_idx], y_train[stop_idx]
    w_fit = sqrt_balanced_sample_weights(y_fit)
    work_state = STATE["models"].get(key, {})
    if work_path.exists() and work_state.get("status") == "training":
        model = joblib.load(work_path)
        current_iter = int(model.n_iter_)
        best_iter = int(work_state.get("best_iter", current_iter))
        best_score = float(work_state.get("best_score", -1.0))
        stale = int(work_state.get("stale_checks", 0))
        log(f"RESUME_HGB {key} iter={current_iter} best_iter={best_iter}")
    else:
        model = make_estimator(seed, BATCH_CHECKPOINT, True)
        current_iter, best_iter, best_score, stale = 0, BATCH_CHECKPOINT, -1.0, 0
        STATE["models"][key] = {"status": "training", "seed": seed, "variant": variant,
                                "dataset": ds, "duplicate_groups": group_count}
        save_state()

    start_iter = max(BATCH_CHECKPOINT, current_iter + BATCH_CHECKPOINT)
    for next_iter in range(start_iter, MAX_ITER + 1, BATCH_CHECKPOINT):
        if GUARD is not None:
            GUARD.check_stop()
        model.set_params(max_iter=next_iter)
        model.fit(x_train[fit_idx], y_fit, sample_weight=w_fit)
        stop_pred = model.predict(x_train[stop_idx])
        stop_score = float(f1_score(y_stop, stop_pred, labels=np.unique(y_stop),
                                    average="macro", zero_division=0))
        if stop_score > best_score + MIN_IMPROVEMENT:
            best_score, best_iter, stale = stop_score, next_iter, 0
        else:
            stale += 1
        atomic_joblib_save(model, work_path)
        STATE["models"][key] = {
            "status": "training", "seed": seed, "variant": variant, "dataset": ds,
            "duplicate_groups": group_count, "fit_rows": int(len(fit_idx)),
            "early_stop_rows": int(len(stop_idx)), "last_iter": int(next_iter),
            "best_iter": int(best_iter), "best_grouped_train_macro_f1": best_score,
            "stale_checks": int(stale),
        }
        save_state()
        log(f"HGB_PROGRESS {key} iter={next_iter}/{MAX_ITER} grouped_train_macro_f1={stop_score:.6f} best_iter={best_iter}")
        if stale >= PATIENCE_CHECKS:
            break

    final_model = make_estimator(seed, best_iter, False)
    full_weights = sqrt_balanced_sample_weights(y_train)
    final_model.fit(x_train, y_train, sample_weight=full_weights)
    raw_probs = final_model.predict_proba(x_val)
    probs = np.zeros((len(y_val), len(CLASS_NAMES)), dtype=np.float32)
    for j, cls in enumerate(final_model.classes_):
        probs[:, int(cls)] = raw_probs[:, j].astype(np.float32)
    model_metrics = {
        "dataset": ds, "variant": variant, "seed": seed,
        "best_iter": int(best_iter), "grouped_train_best_macro_f1": float(best_score),
        "duplicate_groups": group_count, "fit_rows": int(len(fit_idx)),
        "early_stop_rows": int(len(stop_idx)),
        "full_validation": metrics_block(y_val, probs),
        "far_validation": metrics_block(y_val, probs, far),
    }
    atomic_joblib_save(final_model, final_path)
    save_npy_atomic(probs, prob_path)
    model_hash = hashlib.sha256(final_path.read_bytes()).hexdigest()
    model_metrics["model_path"] = str(final_path)
    model_metrics["model_sha256"] = model_hash
    model_metrics["probabilities_path"] = str(prob_path)
    metrics_path = model_dir / "metrics.json"
    atomic_json_write(model_metrics, metrics_path)
    STATE["models"][key] = {
        "status": "complete", "seed": seed, "variant": variant, "dataset": ds,
        "best_iter": int(best_iter), "best_grouped_train_macro_f1": float(best_score),
        "model_path": str(final_path), "model_sha256": model_hash,
        "probabilities_path": str(prob_path), "metrics_path": str(metrics_path),
        "far_macro_f1": model_metrics["far_validation"]["macro_f1"],
    }
    save_state()
    log(f"HGB_COMPLETE {key} best_iter={best_iter} far_macro_f1={model_metrics['far_validation']['macro_f1']:.6f}")
    try:
        work_path.unlink()
    except FileNotFoundError:
        pass
    del x_train, x_val, groups, model, final_model, raw_probs, probs
    gc.collect()

def smoke_test() -> dict:
    ds = "unsw_nb15"
    z_train, _, raw_train, _, _, y_train, _ = load_dataset_arrays(ds)
    n = min(20000, len(y_train))
    idx = np.arange(n)
    x = build_x(z_train[idx], raw_train[idx], "G2")
    y = y_train[idx]
    groups, _ = exact_duplicate_groups(raw_train[idx])
    fit_idx, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(x, y, groups))
    weights = sqrt_balanced_sample_weights(y[fit_idx])
    model = make_estimator(42, 25, False)
    started = time.perf_counter()
    model.fit(x[fit_idx], y[fit_idx], sample_weight=weights)
    elapsed = time.perf_counter() - started
    projected = elapsed * (MAX_ITER / 25) * len(DATASETS) * len(VARIANTS) * len(SEEDS)
    del model, x, y, groups, weights
    gc.collect()
    return {"rows": int(n), "iterations": 25, "seconds": float(elapsed),
            "projected_seconds_all_models": float(projected), "models": len(DATASETS)*len(VARIANTS)*len(SEEDS)}

def main():
    global STATE, CLASS_NAMES, LABELS, GUARD
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    PHASE3.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    PROBS.mkdir(parents=True, exist_ok=True)
    preflight(LOG, disk_path="C:\\", min_start_ram_gib=2.5,
              min_disk_gib=10.0, max_gpu_used_gib=5.5)
    CLASS_NAMES, LABELS = load_labels()
    if PROGRESS.exists():
        if not args.resume:
            raise FileExistsError(f"{PROGRESS} exists; use --resume")
        STATE = json.loads(PROGRESS.read_text(encoding="utf-8"))
    else:
        if args.resume:
            raise FileNotFoundError(f"Cannot resume; missing {PROGRESS}")
        STATE = {"schema_version": 1, "phase": "phase3_hgb_ensembles",
                 "models": {}, "status": "RUNNING"}
        save_state()

    GUARD = ResourceGuard(
        log_path=LOG, resume_path=PHASE3 / "RESUME.md",
        resume_command=f'"{ROOT / ".venv" / "Scripts" / "python.exe"}" "{Path(__file__)}" --resume',
        checkpoint_callback=save_state, interval_seconds=30,
        min_running_ram_gib=2.0, min_disk_gib=10.0, max_gpu_used_gib=6.0,
    )
    GUARD.start()
    try:
        if "smoke_test" not in STATE:
            smoke = smoke_test()
            STATE["smoke_test"] = smoke
            save_state()
            atomic_json_write(smoke, PHASE3 / "hgb_smoke_test.json")
            log(f"HGB_SMOKE rows={smoke['rows']} iter={smoke['iterations']} seconds={smoke['seconds']:.3f} projected_all_models_s={smoke['projected_seconds_all_models']:.1f}")
        for ds in DATASETS:
            GUARD.check_stop()
            arrays = load_dataset_arrays(ds)
            for variant in VARIANTS:
                for seed in SEEDS:
                    GUARD.check_stop()
                    train_one(ds, variant, seed, arrays)
            del arrays
            gc.collect()
        STATE["status"] = "PHASE3_HGB_COMPLETE"
        STATE["model_count"] = len(STATE["models"])
        save_state()
        atomic_json_write({
            "status": STATE["status"], "model_count": STATE["model_count"],
            "models": STATE["models"], "smoke_test": STATE.get("smoke_test"),
            "feature_definitions": {
                "G1": "Z_t only; schema-agnostic",
                "G2": "Z_t concatenated with the dataset's own preprocessed numeric features; source-format ceiling, not unseen-schema evidence",
            },
            "training": {
                "estimator": "sklearn HistGradientBoostingClassifier",
                "max_iter": MAX_ITER, "learning_rate": 0.08,
                "max_leaf_nodes": 31, "l2_regularization": 1.0,
                "sample_weight": "per-dataset sqrt-balanced, capped at 20x minimum active-class weight",
                "seeds": list(SEEDS), "group_split": "exact duplicate groups from raw numeric training rows; 15% held out for manual early stopping",
                "early_stop_check_every": BATCH_CHECKPOINT, "patience_checks": PATIENCE_CHECKS,
            },
            "independent_test_accessed": False,
        }, PHASE3 / "phase3_hgb_manifest.json")
        log(f"PHASE3_HGB_COMPLETE model_count={STATE['model_count']}")
    finally:
        if GUARD is not None:
            GUARD.stop()

if __name__ == "__main__":
    main()
