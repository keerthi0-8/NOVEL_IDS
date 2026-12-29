from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from resource_guard import ResourceGuard, atomic_json_write, preflight

OUT = Path(r"C:\NOVEL_IDS_runs\improve_20261223")
PHASE = OUT / "phase1"
INPUT = ROOT / "data" / "interim" / "stage6_trainval_only"
TAXONOMY_PATH = ROOT / "config" / "taxonomy_unified.yaml"
LOG = PHASE / "phase1_hgb.log"
PROGRESS = PHASE / "hgb_progress.json"
RESUME = PHASE / "HGB_RESUME.md"
DATASETS = ("nsl_kdd", "unsw_nb15")
REPRESENTATIONS = ("raw_numeric", "Z_s", "Z_t")
SMOKE_ROWS = 10000
SMOKE_ITER = 100
CHECKPOINT_ITER = 25
MAX_ITER_CAP = 300
GUARD = None
OPEN_MAPS = []
CURRENT_MODEL = None
CURRENT_MODEL_PATH = None


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()


def flush_maps() -> None:
    for arr in list(OPEN_MAPS):
        try:
            arr.flush()
        except Exception:
            pass


def atomic_joblib_dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp, compress=0)
    os.replace(tmp, path)


def load_labels():
    taxonomy = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))
    classes = list(taxonomy["classes"])
    maps = {
        ds: {row["original_label"]: row["unified_class"] for row in entry["mappings"]}
        for ds, entry in taxonomy["datasets"].items()
    }
    result = {}
    for ds in DATASETS:
        obj = joblib.load(INPUT / f"{ds}_labels.joblib")
        y_train = np.asarray([classes.index(maps[ds][str(x)]) for x in obj["train"]["labels"]], dtype=np.int64)
        y_val = np.asarray([classes.index(maps[ds][str(x)]) for x in obj["validation"]["labels"]], dtype=np.int64)
        result[ds] = (y_train, y_val)
    return classes, result


def sqrt_balanced_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y)
    present = counts > 0
    k = int(present.sum())
    n = len(y)
    class_weight = np.ones(len(counts), dtype=np.float64)
    class_weight[present] = np.sqrt(n / (k * counts[present]))
    weights = class_weight[y].astype(np.float32)
    weights /= max(float(weights.mean()), 1e-12)
    return weights


def metric_dict(y, pred, classes):
    present = np.unique(y)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=present, zero_division=0)
    return {
        "rows": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "weighted_f1": float(np.average(f, weights=s)),
        "per_class": {
            classes[int(c)]: {
                "precision": float(p[i]), "recall": float(r[i]),
                "f1": float(f[i]), "support": int(s[i]),
            } for i, c in enumerate(present)
        },
    }


def feature_path(ds: str, split: str, rep: str) -> Path:
    return PHASE / "features" / ds / split / f"{rep}.npy"


def smoke_test(classes, labels, resume: bool) -> dict:
    path = PHASE / "hgb_smoke_test.json"
    if path.exists() and resume:
        return json.loads(path.read_text(encoding="utf-8"))
    ds = "unsw_nb15"
    x = np.load(feature_path(ds, "train", "Z_t"), mmap_mode="r")
    y, _ = labels[ds]
    n = min(SMOKE_ROWS, len(y))
    indices, _ = train_test_split(
        np.arange(len(y)), train_size=n, random_state=42, stratify=y,
    )
    Xs = np.asarray(x[indices], dtype=np.float32)
    ys = y[indices]
    weights = sqrt_balanced_weights(ys)
    model = HistGradientBoostingClassifier(
        max_iter=SMOKE_ITER, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=42, early_stopping=False,
        warm_start=False,
    )
    start = time.perf_counter()
    model.fit(Xs, ys, sample_weight=weights)
    elapsed = time.perf_counter() - start
    projected_rows = sum(len(labels[d][0]) for d in DATASETS) * len(REPRESENTATIONS)
    projected_seconds_at_300 = elapsed * (projected_rows / n) * (MAX_ITER_CAP / SMOKE_ITER)
    result = {
        "dataset": ds, "representation": "Z_t", "smoke_rows": int(n),
        "smoke_iterations": SMOKE_ITER, "seconds": float(elapsed),
        "projected_total_rows_across_six_models": int(projected_rows),
        "projected_total_seconds_at_300_iterations": float(projected_seconds_at_300),
    }
    atomic_json_write(result, path)
    log(f"HGB_SMOKE_100_ITERATIONS rows={n} seconds={elapsed:.2f} projected_all_six_at_300_s={projected_seconds_at_300:.1f}")
    del model, Xs, ys, weights
    gc.collect()
    return result


def fit_one(ds: str, rep: str, y_train: np.ndarray, y_val: np.ndarray, classes: list[str],
            max_iter: int, resume: bool) -> dict:
    global CURRENT_MODEL, CURRENT_MODEL_PATH
    x_train = np.load(feature_path(ds, "train", rep), mmap_mode="r")
    x_val = np.load(feature_path(ds, "validation", rep), mmap_mode="r")
    OPEN_MAPS.extend([x_train, x_val])
    if len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise RuntimeError(f"Feature/label length mismatch for {ds}/{rep}")
    weights = sqrt_balanced_weights(y_train)
    run_dir = PHASE / "hgb_models" / ds / rep
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model.joblib"
    state_path = run_dir / "progress.json"

    if resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        done = int(state["iterations_done"])
        if not model_path.exists():
            raise RuntimeError(f"Missing HGB checkpoint for {ds}/{rep}; refusing resume")
        model = joblib.load(model_path)
        if int(getattr(model, "n_iter_", 0)) != done:
            raise RuntimeError(f"HGB checkpoint iteration mismatch for {ds}/{rep}")
    else:
        if state_path.exists() or model_path.exists():
            raise FileExistsError(f"Existing HGB state for {ds}/{rep}; use --resume")
        done = 0
        model = HistGradientBoostingClassifier(
            max_iter=CHECKPOINT_ITER, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=42, early_stopping=False,
            warm_start=True,
        )

    CURRENT_MODEL = model
    CURRENT_MODEL_PATH = model_path
    start_time = time.perf_counter()
    while done < max_iter:
        GUARD.check_stop()
        next_iter = min(max_iter, done + CHECKPOINT_ITER)
        model.max_iter = next_iter
        model.warm_start = done > 0
        model.fit(x_train, y_train, sample_weight=weights)
        done = int(model.n_iter_)
        atomic_joblib_dump(model, model_path)
        atomic_json_write({"dataset": ds, "representation": rep, "iterations_done": done,
                           "max_iter": max_iter, "seed": 42}, state_path)
        log(f"HGB_CHECKPOINT {ds}/{rep} iter={done}/{max_iter} elapsed_s={time.perf_counter()-start_time:.1f}")
        GUARD.check_stop()

    pred = model.predict(x_val)
    metrics = metric_dict(y_val, pred, classes)
    metrics.update({
        "dataset": ds, "representation": rep, "max_iter": int(max_iter),
        "seed": 42, "training_seconds": float(time.perf_counter() - start_time),
        "feature_count": int(x_train.shape[1]),
    })
    atomic_json_write(metrics, run_dir / "metrics.json")
    log(f"HGB_COMPLETE {ds}/{rep} macro_f1={metrics['macro_f1']:.6f} accuracy={metrics['accuracy']:.6f}")
    CURRENT_MODEL = None
    CURRENT_MODEL_PATH = None
    del model, x_train, x_val, weights, pred
    gc.collect()
    OPEN_MAPS.clear()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    PHASE.mkdir(parents=True, exist_ok=True)
    preflight(LOG, disk_path="C:\\", min_start_ram_gib=2.5, min_disk_gib=10.0, max_gpu_used_gib=5.5)

    global GUARD
    GUARD = ResourceGuard(
        log_path=LOG, resume_path=RESUME,
        resume_command=f'"{ROOT / ".venv" / "Scripts" / "python.exe"}" "{Path(__file__)}" --resume',
        checkpoint_callback=flush_maps, interval_seconds=30,
        min_running_ram_gib=2.0, min_disk_gib=10.0, max_gpu_used_gib=6.0,
    )
    GUARD.start()
    try:
        classes, labels = load_labels()
        GUARD.check_stop()
        smoke = smoke_test(classes, labels, args.resume)
        GUARD.check_stop()
        projected = float(smoke["projected_total_seconds_at_300_iterations"])
        max_iter = MAX_ITER_CAP
        if projected > 90 * 60:
            max_iter = max(CHECKPOINT_ITER, int((MAX_ITER_CAP * 90 * 60 / projected) // CHECKPOINT_ITER) * CHECKPOINT_ITER)
        reduction = None if max_iter == MAX_ITER_CAP else {
            "from": MAX_ITER_CAP, "to": max_iter, "reason": "100-iteration smoke-test projection exceeded the 90-minute Phase 1 cap",
        }
        log(f"HGB_MAX_ITER_SELECTED {max_iter} reduction={reduction}")

        progress_path = PHASE / "hgb_progress.json"
        if progress_path.exists():
            if not args.resume:
                raise FileExistsError(f"{progress_path} exists; use --resume")
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        else:
            if args.resume:
                raise FileNotFoundError(f"Cannot resume; missing {progress_path}")
            progress = {"schema_version": 1, "phase": "phase1_hgb", "max_iter": max_iter, "completed": {}}
            atomic_json_write(progress, progress_path)
        if int(progress.get("max_iter", max_iter)) != max_iter:
            raise RuntimeError("HGB max_iter differs from saved resume configuration")

        for ds in DATASETS:
            y_train, y_val = labels[ds]
            for rep in REPRESENTATIONS:
                GUARD.check_stop()
                key = f"{ds}/{rep}"
                if progress["completed"].get(key):
                    continue
                metrics = fit_one(ds, rep, y_train, y_val, classes, max_iter, args.resume)
                progress["completed"][key] = metrics
                atomic_json_write(progress, progress_path)
        raw = {ds: progress["completed"][f"{ds}/raw_numeric"]["macro_f1"] for ds in DATASETS}
        zt = {ds: progress["completed"][f"{ds}/Z_t"]["macro_f1"] for ds in DATASETS}
        bottleneck = any(raw[ds] - zt[ds] >= 0.08 for ds in DATASETS)
        result = {
            "max_iter": max_iter, "smoke_test": smoke, "max_iter_reduction": reduction,
            "metrics": progress["completed"],
            "raw_numeric_macro_f1": raw, "Z_t_macro_f1": zt,
            "representation_bottleneck": "confirmed" if bottleneck else "not confirmed",
            "rule": "confirmed if raw numeric HGB macro-F1 exceeds Z_t HGB macro-F1 by at least 8 percentage points on either dataset",
        }
        atomic_json_write(result, PHASE / "phase1_hgb_diagnostic.json")
        progress["status"] = "PHASE1_HGB_COMPLETE"
        atomic_json_write(progress, progress_path)
        log(f"PHASE1_HGB_COMPLETE representation_bottleneck={result['representation_bottleneck']}")
    except SystemExit:
        flush_maps()
        raise
    finally:
        if GUARD is not None:
            GUARD.stop()


if __name__ == "__main__":
    main()
