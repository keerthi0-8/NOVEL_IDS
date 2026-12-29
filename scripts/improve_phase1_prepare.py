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
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS))

from resource_guard import ResourceGuard, atomic_json_write, preflight
import run_stage7_11_experiment as runner
from novel_ids.alignment.stage8 import Stage8SelectiveAlignment, NSL_KDD, UNSW_NB15
from novel_ids.fusion.stage7 import AdaptiveResidualFusion
from novel_ids.fusion.stage9 import UnifiedRepresentation
from novel_ids.transformer.stage10 import Stage10Transformer
from novel_ids.taxonomy.stage11 import load_taxonomy

OUT = Path(r"C:\NOVEL_IDS_runs\improve_20261223")
PHASE = OUT / "phase1"
INPUT = ROOT / "data" / "interim" / "stage6_trainval_only"
TAXONOMY_PATH = ROOT / "config" / "taxonomy_unified.yaml"
VALIDATION_DISTRIBUTIONS = Path(r"C:\NOVEL_IDS_runs\phaseE_validation_repro_20261126\validation_distributions.npz")
PRIMARY = Path(r"C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed43\best.pt")
STAGE5 = Path(r"C:\NOVEL_IDS_runs\stage6\stage5_input_snapshot\best.pt")
LOG = PHASE / "phase1_prepare.log"
PROGRESS = PHASE / "prepare_progress.json"
RESUME = PHASE / "RESUME.md"
DATASETS = ("nsl_kdd", "unsw_nb15")
BATCH = 128
RAW_CHUNK = 20000
NN_CHUNK = 128
NN_TRAIN_CAP = 60000
WEAK_CLASSES = ("UNSW_Analysis", "UNSW_Backdoor", "UNSW_Worms", "UNSW_Shellcode", "NSL_U2R", "NSL_R2L")

OPEN_MAPS = []
GUARD = None
PROGRESS_STATE = {}


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()


def save_progress() -> None:
    atomic_json_write(PROGRESS_STATE, PROGRESS)


def flush_maps() -> None:
    for arr in list(OPEN_MAPS):
        try:
            arr.flush()
        except Exception:
            pass
    try:
        save_progress()
    except Exception:
        pass


def open_memmap(path: Path, shape: tuple[int, ...], dtype=np.float32):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        arr = np.load(path, mmap_mode="r+")
        if arr.shape != shape or arr.dtype != np.dtype(dtype):
            raise RuntimeError(f"Existing cache shape/dtype mismatch: {path}: {arr.shape}/{arr.dtype}")
    else:
        arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    OPEN_MAPS.append(arr)
    return arr


def load_progress(resume: bool) -> None:
    global PROGRESS_STATE
    if PROGRESS.exists():
        if not resume:
            raise FileExistsError(f"{PROGRESS} already exists; use --resume")
        PROGRESS_STATE = json.loads(PROGRESS.read_text(encoding="utf-8"))
    else:
        if resume:
            raise FileNotFoundError(f"Cannot resume; missing {PROGRESS}")
        PROGRESS_STATE = {"schema_version": 1, "phase": "phase1_prepare", "datasets": {}}
        save_progress()


def extract_raw_numeric(helper, ds: str, split: str) -> np.ndarray:
    arr = helper.datasets[ds][split]
    mask = np.asarray(arr["numeric_token_mask"], dtype=bool)
    n = len(arr["numeric_values"])
    path = PHASE / "features" / ds / split / "raw_numeric.npy"
    out = open_memmap(path, (n, int(mask.sum())), np.float32)
    done_key = f"{split}_raw_done"
    done = int(PROGRESS_STATE["datasets"].get(ds, {}).get(done_key, 0))
    for start in range(done, n, RAW_CHUNK):
        GUARD.check_stop()
        end = min(n, start + RAW_CHUNK)
        out[start:end] = np.asarray(arr["numeric_values"][start:end, :][:, mask], dtype=np.float32)
        out.flush()
        PROGRESS_STATE["datasets"].setdefault(ds, {})[done_key] = end
        save_progress()
        log(f"RAW_FEATURES {ds}/{split} rows={end}/{n} columns={int(mask.sum())}")
    return out


def nearest_far_subset(ds: str, train_raw: np.ndarray, val_raw: np.ndarray) -> np.ndarray:
    n_train = train_raw.shape[0]
    n_val = val_raw.shape[0]
    rng = np.random.default_rng(42)
    sample_n = min(NN_TRAIN_CAP, n_train)
    train_idx = np.sort(rng.choice(n_train, size=sample_n, replace=False))
    train = np.asarray(train_raw[train_idx], dtype=np.float32)
    train_norm = np.einsum("ij,ij->i", train, train, dtype=np.float32)
    distance_path = PHASE / "features" / ds / "validation" / "nearest_train_distance.npy"
    distances = open_memmap(distance_path, (n_val,), np.float32)
    done = int(PROGRESS_STATE["datasets"].get(ds, {}).get("nn_done", 0))
    start_time = time.perf_counter()
    for start in range(done, n_val, NN_CHUNK):
        GUARD.check_stop()
        end = min(n_val, start + NN_CHUNK)
        v = np.asarray(val_raw[start:end], dtype=np.float32)
        v_norm = np.einsum("ij,ij->i", v, v, dtype=np.float32)
        d2 = v_norm[:, None] + train_norm[None, :] - 2.0 * (v @ train.T)
        np.maximum(d2, 0.0, out=d2)
        distances[start:end] = np.sqrt(np.min(d2, axis=1))
        distances.flush()
        PROGRESS_STATE["datasets"].setdefault(ds, {})["nn_done"] = end
        save_progress()
        if start == done or time.perf_counter() - start_time >= 60:
            log(f"NEAREST_TRAIN {ds} validation_rows={end}/{n_val} train_sample={sample_n} elapsed_s={time.perf_counter()-start_time:.1f}")
            start_time = time.perf_counter()
    k = max(1, int(np.ceil(0.30 * n_val)))
    far = np.argpartition(np.asarray(distances), n_val - k)[n_val - k:]
    far = np.sort(far.astype(np.int64))
    far_path = PHASE / "features" / ds / "validation" / "far_subset_indices.npy"
    np.save(far_path, far, allow_pickle=False)
    summary = {
        "train_rows": int(n_train), "train_sample_rows": int(sample_n),
        "validation_rows": int(n_val), "far_rows": int(len(far)),
        "distance_p50": float(np.quantile(distances, 0.50)),
        "distance_p70": float(np.quantile(distances, 0.70)),
        "distance_p95": float(np.quantile(distances, 0.95)),
        "distance_max": float(np.max(distances)),
        "train_sample_seed": 42,
        "far_fraction": 0.30,
    }
    PROGRESS_STATE["datasets"].setdefault(ds, {})["nearest_summary"] = summary
    save_progress()
    log(f"FAR_SUBSET_READY {ds} far_rows={len(far)}/{n_val} p70={summary['distance_p70']:.6f}")
    return far


def build_primary_embeddings(helper, branches, ds: str, split: str, level, confidence, group_only, level3_mask, aug_cfg, stage7, stage8, stage9, stage10):
    arr = helper.datasets[ds][split]
    n = len(arr["numeric_values"])
    base = PHASE / "features" / ds / split
    zs_mm = open_memmap(base / "Z_s.npy", (n, 128), np.float32)
    zt_mm = open_memmap(base / "Z_t.npy", (n, 128), np.float32)
    done_key = f"{split}_embedding_done"
    done = int(PROGRESS_STATE["datasets"].get(ds, {}).get(done_key, 0))
    rng = torch.Generator(device=runner.DEVICE)
    rng.manual_seed(4200 + (0 if ds == "nsl_kdd" else 1) + (0 if split == "train" else 100))
    start_time = time.perf_counter()
    for start in range(done, n, BATCH):
        GUARD.check_stop()
        end = min(n, start + BATCH)
        idx = np.arange(start, end, dtype=np.int64)
        batch = runner.source_batch(helper, branches, ds, split, idx, False, rng, level3_mask, aug_cfg)
        source_id = NSL_KDD if ds == "nsl_kdd" else UNSW_NB15
        sid = torch.full((len(idx),), source_id, device=runner.DEVICE, dtype=torch.long)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            gate_out = stage7(batch["Z_s"], batch["R_proj"])
            align = stage8(
                gate_out["Z_f"], batch["Z_d"], sid, batch["available"],
                level.expand(len(idx), -1), confidence.expand(len(idx), -1),
                group_only.expand(len(idx), -1),
            )
            fused = stage9(
                z_s=batch["Z_s"], r=batch["R"], r_proj=batch["R_proj"],
                gate=gate_out["G"], a=align["A"], u=align["U"],
                c=align["C"], z_f=gate_out["Z_f"],
            )
            transformed = stage10(batch["tokens"], fused["Z_u"], batch["available"])
        zs = batch["Z_s"].float().cpu().numpy()
        zt = transformed["Z_t"].float().cpu().numpy()
        if not np.isfinite(zs).all() or not np.isfinite(zt).all():
            raise FloatingPointError(f"Non-finite embeddings for {ds}/{split} rows {start}:{end}")
        zs_mm[start:end] = zs
        zt_mm[start:end] = zt
        if ((end // BATCH) % 4 == 0) or end == n:
            zs_mm.flush()
            zt_mm.flush()
            PROGRESS_STATE["datasets"].setdefault(ds, {})[done_key] = end
            save_progress()
        if start == done or time.perf_counter() - start_time >= 60:
            log(f"EMBEDDING_CACHE {ds}/{split} rows={end}/{n} elapsed_s={time.perf_counter()-start_time:.1f} free_ram_gib={runner.free_ram_gb():.2f}")
            start_time = time.perf_counter()
        del batch, gate_out, align, fused, transformed, zs, zt
        if (end // BATCH) % 8 == 0:
            gc.collect()
            torch.cuda.empty_cache()
    zs_mm.flush()
    zt_mm.flush()
    return zs_mm, zt_mm


def metrics_for_subset(y: np.ndarray, pred: np.ndarray, subset: np.ndarray | None, class_names: list[str]) -> dict:
    if subset is not None:
        y = y[subset]
        pred = pred[subset]
    present = np.unique(y)
    p, r, f1, support = precision_recall_fscore_support(
        y, pred, labels=present, zero_division=0,
    )
    return {
        "rows": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": {
            class_names[int(c)]: {
                "precision": float(p[i]), "recall": float(r[i]),
                "f1": float(f1[i]), "support": int(support[i]),
            } for i, c in enumerate(present)
        },
    }


def validation_diagnostics(labels, far_indices: dict[str, np.ndarray], taxonomy) -> dict:
    z = np.load(VALIDATION_DISTRIBUTIONS, allow_pickle=False)
    report = {"source": str(VALIDATION_DISTRIBUTIONS), "ple_c_far_protocol": "unavailable_from_saved_row-level validation predictions"}
    for ds in DATASETS:
        y = np.asarray(labels[ds]["validation"], dtype=np.int64)
        saved_y = np.asarray(z[f"{ds}_labels"], dtype=np.int64)
        if not np.array_equal(y, saved_y):
            raise RuntimeError(f"Saved validation labels do not match the train/validation label artifact for {ds}")
        probabilities = np.asarray(z[f"{ds}_probabilities"], dtype=np.float32)
        pred = probabilities.argmax(axis=1).astype(np.int64)
        far = far_indices[ds]
        full_metrics = metrics_for_subset(y, pred, None, list(taxonomy.classes))
        far_metrics = metrics_for_subset(y, pred, far, list(taxonomy.classes))
        cm = confusion_matrix(y, pred, labels=np.arange(len(taxonomy.classes)))
        cm_path = PHASE / f"{ds}_validation_confusion_matrix.csv"
        np.savetxt(cm_path, cm, delimiter=",", fmt="%d")
        weak_errors = {}
        for name in WEAK_CLASSES:
            if name not in taxonomy.classes:
                continue
            cls = taxonomy.classes.index(name)
            wrong = CounterLike()
            for actual, predicted in zip(y[y == cls], pred[y == cls]):
                if int(predicted) != cls:
                    wrong.add(taxonomy.classes[int(predicted)])
            weak_errors[name] = wrong.top(8)
        report[ds] = {
            "full_validation": full_metrics,
            "far_subset": far_metrics,
            "far_subset_rows": int(len(far)),
            "weak_class_wrong_predictions": weak_errors,
            "confusion_matrix_csv": str(cm_path),
        }
    return report


class CounterLike:
    def __init__(self):
        self.values = {}

    def add(self, key):
        self.values[key] = self.values.get(key, 0) + 1

    def top(self, n):
        return [{"predicted_as": k, "count": v} for k, v in sorted(self.values.items(), key=lambda x: (-x[1], x[0]))[:n]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    PHASE.mkdir(parents=True, exist_ok=True)
    preflight(LOG, disk_path="C:\\", min_start_ram_gib=2.5, min_disk_gib=10.0, max_gpu_used_gib=5.5)
    load_progress(args.resume)

    global GUARD
    GUARD = ResourceGuard(
        log_path=LOG, resume_path=RESUME,
        resume_command=f'"{ROOT / ".venv" / "Scripts" / "python.exe"}" "{Path(__file__)}" --resume',
        checkpoint_callback=flush_maps, interval_seconds=30,
        min_running_ram_gib=2.0, min_disk_gib=10.0, max_gpu_used_gib=6.0,
    )
    GUARD.start()

    try:
        torch.set_num_threads(4)
        try:
            torch.set_num_interop_threads(4)
        except RuntimeError:
            pass
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.manual_seed(42)
        np.random.seed(42)

        helper_attempt = int(PROGRESS_STATE.get("helper_attempt", 0)) + 1
        PROGRESS_STATE["helper_attempt"] = helper_attempt
        save_progress()
        runner.RUN_DIR = PHASE / f"helper_loader_{helper_attempt:02d}"
        runner.DEVICE = torch.device("cuda")
        runner.ABLATION_MODE = "full"
        runner.HEAD_MODE = "unified"
        runner.CACHE_ROOT = None
        helper, branches = runner.read_data()
        # The Stage6 helper is constructed through a legacy config path. Force
        # both frozen Stage5 and accepted Stage6 branches onto the same device.
        helper.stage5 = helper.stage5.to(runner.DEVICE).eval()
        for parameter in helper.stage5.parameters():
            parameter.requires_grad_(False)
        branches = branches.to(runner.DEVICE).eval()
        log(f"MODEL_DEVICE_CHECK stage5={next(helper.stage5.parameters()).device} stage6={next(branches.parameters()).device}")
        runner.helper = helper
        (PHASE / "input_memmaps").mkdir(parents=True, exist_ok=True)
        runner.memmap_dataset_inputs(helper, PHASE / "input_memmaps", LOG)

        taxonomy = load_taxonomy(TAXONOMY_PATH, purpose="evaluation")
        runner.taxonomy = taxonomy
        labels = runner.load_labels(taxonomy)
        level, confidence, group_only, level3_mask = runner.make_metadata()
        aug_ckpt = torch.load(STAGE5, map_location="cpu", weights_only=False)
        aug_cfg = aug_ckpt["config"]
        del aug_ckpt

        primary_ckpt = torch.load(PRIMARY, map_location="cpu", weights_only=False)
        stage7 = AdaptiveResidualFusion().to(runner.DEVICE)
        stage8 = Stage8SelectiveAlignment(coral_lambda=0.05, mode="compatibility").to(runner.DEVICE)
        stage9 = UnifiedRepresentation()
        stage10 = Stage10Transformer().to(runner.DEVICE)
        stage7.load_state_dict(primary_ckpt["stage7"], strict=True)
        stage8.load_state_dict(primary_ckpt["stage8"], strict=True)
        stage10.load_state_dict(primary_ckpt["stage10"], strict=True)
        del primary_ckpt
        for module in (stage7, stage8, stage10):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        stage9.eval()

        far_indices = {}
        for ds in DATASETS:
            GUARD.check_stop()
            train_raw = extract_raw_numeric(helper, ds, "train")
            val_raw = extract_raw_numeric(helper, ds, "validation")
            far_indices[ds] = nearest_far_subset(ds, train_raw, val_raw)
            del train_raw, val_raw
            gc.collect()

        # Timed 100-batch smoke test before the complete frozen feature extraction.
        smoke_ds = "unsw_nb15"
        smoke_arr = helper.datasets[smoke_ds]["train"]
        smoke_rng = torch.Generator(device=runner.DEVICE).manual_seed(4202)
        t0 = time.perf_counter()
        for i in range(100):
            GUARD.check_stop()
            idx = np.arange(i * BATCH, (i + 1) * BATCH, dtype=np.int64)
            if idx[-1] >= len(smoke_arr["numeric_values"]):
                idx = np.arange(0, BATCH, dtype=np.int64)
            batch = runner.source_batch(helper, branches, smoke_ds, "train", idx, False, smoke_rng, level3_mask, aug_cfg)
            sid = torch.full((len(idx),), UNSW_NB15, device=runner.DEVICE, dtype=torch.long)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                gate_out = stage7(batch["Z_s"], batch["R_proj"])
                align = stage8(gate_out["Z_f"], batch["Z_d"], sid, batch["available"],
                               level.expand(len(idx), -1), confidence.expand(len(idx), -1),
                               group_only.expand(len(idx), -1))
                fused = stage9(z_s=batch["Z_s"], r=batch["R"], r_proj=batch["R_proj"],
                               gate=gate_out["G"], a=align["A"], u=align["U"], c=align["C"], z_f=gate_out["Z_f"])
                transformed = stage10(batch["tokens"], fused["Z_u"], batch["available"])
            if not torch.isfinite(transformed["Z_t"]).all():
                raise FloatingPointError("Non-finite Z_t during 100-batch smoke test")
            del batch, gate_out, align, fused, transformed
        smoke_seconds = time.perf_counter() - t0
        projected_batches = sum(
            int(np.ceil(len(helper.datasets[d][s]["numeric_values"]) / BATCH))
            for d in DATASETS for s in ("train", "validation")
        )
        log(f"SMOKE_100_BATCHES_COMPLETE seconds={smoke_seconds:.2f} projected_total_batches={projected_batches} projected_feature_seconds={smoke_seconds * projected_batches / 100:.1f}")
        gc.collect()
        torch.cuda.empty_cache()

        for ds in DATASETS:
            for split in ("train", "validation"):
                GUARD.check_stop()
                build_primary_embeddings(helper, branches, ds, split, level, confidence, group_only,
                                         level3_mask, aug_cfg, stage7, stage8, stage9, stage10)
                gc.collect()
                torch.cuda.empty_cache()

        report = validation_diagnostics(labels, far_indices, taxonomy)
        report["nearest_neighbor_method"] = {
            "features": "preprocessed numeric_values selected by numeric_token_mask",
            "train_subsample_max": NN_TRAIN_CAP,
            "train_subsample_seed": 42,
            "validation_chunk_rows": NN_CHUNK,
            "far_subset_definition": "top 30% of nearest-training Euclidean distance",
        }
        report["ple_c_far_protocol"] = (
            "unavailable_from_saved_row-level validation predictions; PLE C folder contains aggregate validation history but no row-level prediction array"
        )
        report["embedding_cache"] = "clean (no augmentation) frozen primary Z_s and Z_t for train and validation"
        report["smoke_test"] = {
            "batches": 100, "batch_size": BATCH, "seconds": float(smoke_seconds),
            "projected_batches": int(projected_batches),
            "projected_feature_seconds": float(smoke_seconds * projected_batches / 100),
        }
        atomic_json_write(report, PHASE / "phase1_validation_diagnostics.json")
        PROGRESS_STATE["status"] = "PHASE1_PREPARE_COMPLETE"
        PROGRESS_STATE["validation_report"] = str(PHASE / "phase1_validation_diagnostics.json")
        save_progress()
        log("PHASE1_PREPARE_COMPLETE")
    except SystemExit:
        flush_maps()
        raise
    finally:
        if GUARD is not None:
            GUARD.stop()


if __name__ == "__main__":
    main()
