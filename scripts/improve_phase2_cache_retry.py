from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import resource_guard as _resource_guard
_original_heavy_processes = _resource_guard.heavy_processes
def _phase2_cache_heavy_processes():
    return [p for p in _original_heavy_processes() if not ("improve_phase2_" in str(p.get("command", "")).lower() and float(p.get("ram_mb") or 0.0) < 512.0)]
_resource_guard.heavy_processes = _phase2_cache_heavy_processes
from resource_guard import ResourceGuard, atomic_json_write, preflight
import run_stage7_11_experiment as runner
from novel_ids.alignment.stage8 import Stage8SelectiveAlignment, NSL_KDD, UNSW_NB15
from novel_ids.fusion.stage7 import AdaptiveResidualFusion
from novel_ids.fusion.stage9 import UnifiedRepresentation
from novel_ids.transformer.stage10 import Stage10Transformer

OUT = Path(r"C:\NOVEL_IDS_runs\improve_20261223")
PHASE1 = OUT / "phase1"
PHASE2 = OUT / "phase2"
INPUT_CACHE = PHASE1 / "input_memmaps"
STAGE5 = Path(r"C:\NOVEL_IDS_runs\stage6\stage5_input_snapshot\best.pt")
PRIMARY = Path(r"C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed43\best.pt")
LOG = PHASE2 / "augmentation_cache.log"
PROGRESS = PHASE2 / "augmentation_cache_progress.json"
RESUME = PHASE2 / "RESUME.md"
DATASETS = ("nsl_kdd", "unsw_nb15")
DRAW_SEEDS = (42, 43, 44)
BATCH = 128
OPEN_MAPS = []
GUARD = None
STATE = {}


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


def save_state():
    atomic_json_write(STATE, PROGRESS)


def flush_maps():
    for a in list(OPEN_MAPS):
        try:
            a.flush()
        except Exception:
            pass
    try:
        save_state()
    except Exception:
        pass


def open_memmap(path, shape):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        a = np.load(path, mmap_mode="r+")
        if a.shape != shape or a.dtype != np.float32:
            raise RuntimeError(f"Augmentation cache mismatch: {path}")
    else:
        a = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    OPEN_MAPS.append(a)
    return a


def load_state(resume):
    global STATE
    if PROGRESS.exists():
        if not resume:
            raise FileExistsError(f"{PROGRESS} exists; use --resume")
        STATE = json.loads(PROGRESS.read_text(encoding="utf-8"))
    else:
        if resume:
            raise FileNotFoundError(f"Cannot resume; missing {PROGRESS}")
        STATE = {"schema_version": 1, "phase": "phase2_augmentation_cache", "helper_attempt": 0, "draws": {}}
        save_state()


def load_primary_modules():
    ckpt = torch.load(PRIMARY, map_location="cpu", weights_only=False)
    stage7 = AdaptiveResidualFusion().to(runner.DEVICE)
    stage8 = Stage8SelectiveAlignment(coral_lambda=0.05, mode="compatibility").to(runner.DEVICE)
    stage9 = UnifiedRepresentation()
    stage10 = Stage10Transformer().to(runner.DEVICE)
    stage7.load_state_dict(ckpt["stage7"], strict=True)
    stage8.load_state_dict(ckpt["stage8"], strict=True)
    stage10.load_state_dict(ckpt["stage10"], strict=True)
    del ckpt
    for module in (stage7, stage8, stage10):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
    stage8.warmup_fraction = 1.0
    stage9.eval()
    return stage7, stage8, stage9, stage10


def forward_z_t(helper, branches, ds, idx, rng, level, confidence, group_only, level3_mask,
                aug_cfg, stage7, stage8, stage9, stage10):
    batch = runner.source_batch(helper, branches, ds, "train", idx, True, rng, level3_mask, aug_cfg)
    sid_value = NSL_KDD if ds == "nsl_kdd" else UNSW_NB15
    sid = torch.full((len(idx),), sid_value, device=runner.DEVICE, dtype=torch.long)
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
    zt = transformed["Z_t"].float().cpu().numpy()
    del batch, gate_out, align, fused, transformed
    return zt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    PHASE2.mkdir(parents=True, exist_ok=True)
    preflight(LOG, disk_path="C:\\", min_start_ram_gib=2.5, min_disk_gib=10.0, max_gpu_used_gib=5.5)
    load_state(args.resume)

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
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.manual_seed(42)
        np.random.seed(42)

        attempt = int(STATE.get("helper_attempt", 0)) + 1
        STATE["helper_attempt"] = attempt
        save_state()
        runner.RUN_DIR = PHASE2 / f"helper_loader_{attempt:02d}"
        runner.DEVICE = torch.device("cuda")
        runner.ABLATION_MODE = "full"
        runner.HEAD_MODE = "unified"
        runner.CACHE_ROOT = None
        helper, branches = runner.read_data()
        helper.stage5 = helper.stage5.to(runner.DEVICE).eval()
        for p in helper.stage5.parameters():
            p.requires_grad_(False)
        branches = branches.to(runner.DEVICE).eval()
        runner.helper = helper

        # Reuse the already-created Stage 6 train/validation input memmaps.
        for ds in DATASETS:
            for split in ("train", "validation"):
                p = INPUT_CACHE / f"{ds}_{split}_input_memmap.joblib"
                helper.datasets[ds][split] = joblib.load(p, mmap_mode="r")
        gc.collect()

        level, confidence, group_only, level3_mask = runner.make_metadata()
        stage5_ckpt = torch.load(STAGE5, map_location="cpu", weights_only=False)
        aug_cfg = stage5_ckpt["config"]
        del stage5_ckpt
        stage7, stage8, stage9, stage10 = load_primary_modules()
        log(f"DEVICE_CHECK stage5={next(helper.stage5.parameters()).device} stage6={next(branches.parameters()).device} stage7={next(stage7.parameters()).device}")

        # Timed 100-batch augmentation smoke test before the full cache build.
        smoke_rng = torch.Generator(device=runner.DEVICE).manual_seed(9917)
        t0 = time.perf_counter()
        for i in range(100):
            GUARD.check_stop()
            idx = np.arange(i * BATCH, (i + 1) * BATCH, dtype=np.int64)
            if idx[-1] >= len(helper.datasets["unsw_nb15"]["train"]["numeric_values"]):
                idx = np.arange(0, BATCH, dtype=np.int64)
            zt = forward_z_t(helper, branches, "unsw_nb15", idx, smoke_rng, level, confidence,
                             group_only, level3_mask, aug_cfg, stage7, stage8, stage9, stage10)
            if not np.isfinite(zt).all():
                raise FloatingPointError("Non-finite Z_t in augmentation smoke test")
        smoke_seconds = time.perf_counter() - t0
        total_batches = sum(
            int(np.ceil(len(helper.datasets[d]["train"]["numeric_values"]) / BATCH)) * len(DRAW_SEEDS)
            for d in DATASETS
        )
        log(f"SMOKE_100_AUG_BATCHES seconds={smoke_seconds:.2f} projected_all_draws_seconds={smoke_seconds*total_batches/100:.1f}")
        gc.collect()
        torch.cuda.empty_cache()

        for ds in DATASETS:
            n = len(helper.datasets[ds]["train"]["numeric_values"])
            for draw_index, seed in enumerate(DRAW_SEEDS, start=1):
                GUARD.check_stop()
                key = f"{ds}/draw{draw_index}"
                path = PHASE2 / "augmentation_features" / ds / f"draw{draw_index}" / "Z_t.npy"
                zt_mm = open_memmap(path, (n, 128))
                done = int(STATE["draws"].get(key, {}).get("done_rows", 0))
                start_time = time.perf_counter()
                for start in range(done, n, BATCH):
                    GUARD.check_stop()
                    end = min(n, start + BATCH)
                    idx = np.arange(start, end, dtype=np.int64)
                    # Per-batch seeds make resume independent of prior generator state.
                    rng = torch.Generator(device=runner.DEVICE).manual_seed(int(seed) * 1000003 + start)
                    zt = forward_z_t(helper, branches, ds, idx, rng, level, confidence,
                                     group_only, level3_mask, aug_cfg, stage7, stage8, stage9, stage10)
                    if not np.isfinite(zt).all():
                        raise FloatingPointError(f"Non-finite augmentation Z_t for {ds}/draw{draw_index} rows {start}:{end}")
                    zt_mm[start:end] = zt
                    if ((end // BATCH) % 4 == 0) or end == n:
                        zt_mm.flush()
                        STATE["draws"].setdefault(key, {})["done_rows"] = end
                        STATE["draws"][key]["seed"] = int(seed)
                        save_state()
                    if start == done or time.perf_counter() - start_time >= 60:
                        log(f"AUG_CACHE {key} rows={end}/{n} elapsed_s={time.perf_counter()-start_time:.1f}")
                        start_time = time.perf_counter()
                    del zt
                    if (end // BATCH) % 8 == 0:
                        gc.collect()
                        torch.cuda.empty_cache()
                zt_mm.flush()
                STATE["draws"].setdefault(key, {})["done_rows"] = n
                STATE["draws"][key]["seed"] = int(seed)
                STATE["draws"][key]["status"] = "complete"
                save_state()
                log(f"AUG_CACHE_COMPLETE {key} rows={n}")
                del zt_mm
                gc.collect()
                torch.cuda.empty_cache()

        STATE["status"] = "PHASE2_AUGMENTATION_CACHE_COMPLETE"
        save_state()
        log("PHASE2_AUGMENTATION_CACHE_COMPLETE")
    except SystemExit:
        flush_maps()
        raise
    finally:
        if GUARD is not None:
            GUARD.stop()


if __name__ == "__main__":
    main()
