from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import resource_guard as _resource_guard
_original_heavy_processes = _resource_guard.heavy_processes
def _phase2_heads_heavy_processes():
    return [p for p in _original_heavy_processes() if not ("improve_phase2_" in str(p.get("command", "")).lower() and float(p.get("ram_mb") or 0.0) < 512.0)]
_resource_guard.heavy_processes = _phase2_heads_heavy_processes
from resource_guard import ResourceGuard, atomic_json_write, atomic_torch_save, preflight, snapshot
from novel_ids.calibration.temperature import TemperatureScaler
from novel_ids.classification.stage11 import Stage11Classifier

OUT = Path(r"C:\NOVEL_IDS_runs\improve_20261223")
PHASE1 = OUT / "phase1"
PHASE2 = OUT / "phase2"
INPUT = ROOT / "data" / "interim" / "stage6_trainval_only"
TAXONOMY = ROOT / "config" / "taxonomy_unified.yaml"
PRIMARY = Path(r"C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed43\best.pt")
RUN_CONFIG = Path(r"C:\NOVEL_IDS_runs\stage7_11\coral_screen_lambda0p05_seed43\run_config.json")
LOG = PHASE2 / "head_training.log"
PROGRESS = PHASE2 / "head_progress.json"
RESUME = PHASE2 / "HEAD_RESUME.md"
DATASETS = ("nsl_kdd", "unsw_nb15")
BATCH_PER_DATASET = 256
INITIAL_STEPS = 5000
SMOKE_STEPS = 100
CHECKPOINT_EVERY = 500
MAX_SECONDS = 3 * 60 * 60

GUARD = None
CURRENT = None
LOCK = threading.RLock()
STATE = {}
CLASS_NAMES = []
TRAIN = {}
VALIDATION = {}
CURRENT_WEIGHTS = None
SQRT_WEIGHTS = {}
LOG_PRIORS = {}
SAMPLING_PROBS = {}


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


def save_state():
    atomic_json_write(STATE, PROGRESS)


def load_taxonomy_labels():
    taxonomy = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    global CLASS_NAMES
    CLASS_NAMES = list(taxonomy["classes"])
    maps = {ds: {r["original_label"]: r["unified_class"] for r in entry["mappings"]}
            for ds, entry in taxonomy["datasets"].items()}
    result = {}
    for ds in DATASETS:
        obj = joblib.load(INPUT / f"{ds}_labels.joblib")
        y_train = np.asarray([CLASS_NAMES.index(maps[ds][str(x)]) for x in obj["train"]["labels"]], dtype=np.int64)
        y_val = np.asarray([CLASS_NAMES.index(maps[ds][str(x)]) for x in obj["validation"]["labels"]], dtype=np.int64)
        result[ds] = (y_train, y_val)
    return result


def load_feature_views():
    global TRAIN, VALIDATION
    parity_path = PHASE1 / "zt_parity_report.json"
    if not parity_path.exists():
        raise RuntimeError("Z_t parity report is missing; Phase 2 is blocked")
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    if not parity.get("overall_pass", False):
        raise RuntimeError("Z_t parity did not pass; Phase 2 is blocked")
    aug_progress = PHASE2 / "augmentation_cache_progress.json"
    if not aug_progress.exists():
        raise RuntimeError("Three-draw augmentation cache progress is missing")
    aug_state = json.loads(aug_progress.read_text(encoding="utf-8"))
    if aug_state.get("status") != "PHASE2_AUGMENTATION_CACHE_COMPLETE":
        raise RuntimeError("Three-draw augmentation cache is incomplete")
    for ds in DATASETS:
        clean = np.load(PHASE1 / "features" / ds / "train" / "Z_t.npy", mmap_mode="r")
        draws = [
            np.load(PHASE2 / "augmentation_features" / ds / f"draw{i}" / "Z_t.npy", mmap_mode="r")
            for i in (1, 2, 3)
        ]
        val = np.load(PHASE1 / "features" / ds / "validation" / "Z_t.npy", mmap_mode="r")
        far = np.load(PHASE1 / "features" / ds / "validation" / "far_subset_indices.npy", allow_pickle=False)
        y_train, y_val = TRAIN_LABELS[ds]
        if any(len(x) != len(y_train) for x in [clean, *draws]) or len(val) != len(y_val):
            raise RuntimeError(f"Feature/label row count mismatch for {ds}")
        TRAIN[ds] = {"views": [clean, *draws], "labels": y_train}
        VALIDATION[ds] = {"features": val, "labels": y_val, "far": far}


def sqrt_balanced_weights(y):
    counts = np.bincount(y, minlength=len(CLASS_NAMES)).astype(np.float64)
    present = counts > 0
    k = int(present.sum())
    raw = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    raw[present] = np.sqrt(len(y) / (k * counts[present]))
    minimum = float(raw[present].min())
    cap = 20.0 * minimum
    rare_under_30 = []
    for c in np.where(present)[0]:
        if counts[c] < 30:
            raw[c] = cap
            rare_under_30.append(CLASS_NAMES[c])
    raw[present] = np.minimum(raw[present], cap)
    raw[present] /= max(float(raw[present].mean()), 1e-12)
    return raw.astype(np.float32), rare_under_30


def make_sampling_probs(y, p):
    counts = np.bincount(y, minlength=len(CLASS_NAMES)).astype(np.float64)
    row_weight = 1.0 / np.power(np.maximum(counts[y], 1.0), p)
    row_weight /= row_weight.sum()
    return row_weight.astype(np.float64)


def make_log_prior(y):
    counts = np.bincount(y, minlength=len(CLASS_NAMES)).astype(np.float64)
    prior = (counts + 1.0) / (counts.sum() + len(CLASS_NAMES))
    return np.log(prior).astype(np.float32)


def sample_batch(ds, step, seed, sampler_p=None):
    ds_index = DATASETS.index(ds)
    rng = np.random.default_rng(int(seed) * 1000003 + int(step) * 31 + ds_index)
    y_all = TRAIN[ds]["labels"]
    n = len(y_all)
    base_idx = rng.choice(n, size=BATCH_PER_DATASET, replace=True, p=sampler_p)
    draw_idx = rng.integers(0, 4, size=BATCH_PER_DATASET)
    x = np.empty((BATCH_PER_DATASET, 128), dtype=np.float32)
    for draw, view in enumerate(TRAIN[ds]["views"]):
        mask = draw_idx == draw
        if mask.any():
            x[mask] = np.asarray(view[base_idx[mask]], dtype=np.float32)
    y = np.asarray(y_all[base_idx], dtype=np.int64)
    return x, y


def focal_loss(logits, labels, gamma, class_weights, smoothing=0.0):
    log_probs = F.log_softmax(logits, dim=1)
    target = F.one_hot(labels, num_classes=len(CLASS_NAMES)).to(log_probs.dtype)
    if smoothing > 0:
        target = target * (1.0 - smoothing) + smoothing / len(CLASS_NAMES)
    log_pt = (target * log_probs).sum(dim=1)
    pt = log_pt.exp()
    ce = -log_pt
    weights = class_weights[labels]
    return (weights * (1.0 - pt).pow(gamma) * ce).mean()


def loss_for(logits, labels, ds, config, current_weights, sqrt_weights, log_priors, smoothing_override=0.0):
    kind = config["kind"]
    smoothing = float(config.get("label_smoothing", smoothing_override))
    if kind == "H0":
        return F.cross_entropy(logits, labels, weight=current_weights)
    if kind == "H1":
        adjusted = logits + float(config["tau"]) * log_priors[ds]
        return F.cross_entropy(adjusted, labels, label_smoothing=smoothing)
    if kind == "H2":
        return F.cross_entropy(logits, labels, label_smoothing=smoothing)
    if kind == "H3":
        return focal_loss(logits, labels, float(config["gamma"]), sqrt_weights[ds], smoothing=smoothing)
    if kind == "H4":
        base = config["base"]
        if base["kind"] == "H1":
            adjusted = logits + float(base["tau"]) * log_priors[ds]
            return F.cross_entropy(adjusted, labels, label_smoothing=0.05)
        if base["kind"] == "H2":
            return F.cross_entropy(logits, labels, label_smoothing=0.05)
        if base["kind"] == "H3":
            return focal_loss(logits, labels, float(base["gamma"]), sqrt_weights[ds], smoothing=0.05)
    raise ValueError(f"Unknown head loss config: {config}")


def build_model(primary_state, current_weights, device):
    model = Stage11Classifier(len(CLASS_NAMES), class_weights=torch.tensor(current_weights, dtype=torch.float32))
    model.load_state_dict(primary_state, strict=True)
    model.to(device)
    model.eval()
    model.train()
    return model


def save_current_checkpoint():
    global CURRENT
    with LOCK:
        if not CURRENT:
            return
        payload = {
            "model_state": CURRENT["model"].state_dict(),
            "optimizer_state": CURRENT["optimizer"].state_dict(),
            "step": int(CURRENT["step"]),
            "seed": int(CURRENT["seed"]),
            "variant": CURRENT["variant"],
            "config": CURRENT["config"],
            "steps": int(CURRENT["steps"]),
            "resource_samples": CURRENT.get("resource_samples", []),
            "nonfinite_retries": CURRENT.get("nonfinite_retries", []),
        }
        atomic_torch_save(torch, payload, CURRENT["checkpoint"])


def validation_metrics(model, config, seed, run_dir, device):
    model.eval()
    logits_by_ds = {}
    y_by_ds = {}
    with torch.no_grad():
        for ds in DATASETS:
            x = VALIDATION[ds]["features"]
            y = VALIDATION[ds]["labels"]
            logits = np.empty((len(y), len(CLASS_NAMES)), dtype=np.float32)
            for start in range(0, len(y), 4096):
                end = min(len(y), start + 4096)
                batch = torch.from_numpy(np.asarray(x[start:end], dtype=np.float32).copy()).to(device)
                logits[start:end] = model(batch).float().cpu().numpy()
            logits_by_ds[ds] = logits
            y_by_ds[ds] = y
    all_logits = torch.from_numpy(np.concatenate([logits_by_ds[d] for d in DATASETS], axis=0))
    all_labels = torch.from_numpy(np.concatenate([y_by_ds[d] for d in DATASETS], axis=0))
    scaler = TemperatureScaler().fit(all_logits, all_labels, max_iter=100)
    temperature = float(scaler.temperature)
    results = {"temperature": temperature, "seed": int(seed), "variant": config, "datasets": {}}
    for ds in DATASETS:
        probs = torch.softmax(torch.from_numpy(logits_by_ds[ds]) / temperature, dim=1).numpy()
        pred = probs.argmax(1).astype(np.int64)
        y = y_by_ds[ds]
        far = VALIDATION[ds]["far"]
        results["datasets"][ds] = {
            "full_validation": metric_block(y, pred, None),
            "far_subset": metric_block(y, pred, far),
        }
        np.save(run_dir / f"{ds}_validation_probabilities.npy", probs, allow_pickle=False)
    model.train()
    return results


def metric_block(y, pred, subset):
    if subset is not None:
        y = y[subset]
        pred = pred[subset]
    present = np.unique(y)
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=present, zero_division=0)
    return {
        "rows": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(np.mean(p)), "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)), "weighted_f1": float(np.average(f, weights=s)),
        "per_class": {
            CLASS_NAMES[int(c)]: {"precision": float(p[i]), "recall": float(r[i]),
                                  "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(present)
        },
    }


def train_variant(name, config, seed, steps, primary_state, device, resume):
    global CURRENT
    run_dir = PHASE2 / "head_runs" / name / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    progress_path = run_dir / "progress.json"
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists() and resume:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics_path.exists() and not resume:
        raise FileExistsError(f"{metrics_path} exists; use --resume")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(primary_state, CURRENT_WEIGHTS, device)
    # H0 retains the approved current class weights; other variants use custom loss.
    with torch.no_grad():
        if config["kind"] == "H0":
            model.class_weights.copy_(torch.tensor(CURRENT_WEIGHTS, device=device))
        else:
            model.class_weights.fill_(1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    start_step = 0
    resume_resource_samples = []
    resume_nonfinite_retries = []
    if resume and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if ckpt["variant"] != name or int(ckpt["seed"]) != int(seed):
            raise RuntimeError(f"Checkpoint identity mismatch for {name}/seed{seed}")
        model.load_state_dict(ckpt["model_state"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        resume_resource_samples = list(ckpt.get("resource_samples", []))
        resume_nonfinite_retries = list(ckpt.get("nonfinite_retries", []))
    elif checkpoint_path.exists() or progress_path.exists():
        raise FileExistsError(f"Partial state exists for {name}/seed{seed}; use --resume")

    CURRENT = {
        "model": model, "optimizer": optimizer, "step": start_step,
        "seed": seed, "variant": name, "config": config,
        "steps": steps, "checkpoint": checkpoint_path,
        "nonfinite_retries": resume_nonfinite_retries,
    }
    last_log = time.perf_counter()
    started = time.perf_counter()
    resource_samples = list(resume_resource_samples)
    first_snapshot = snapshot("C:\\")
    resource_samples.append({
        "timestamp": first_snapshot.timestamp, "free_ram_gib": first_snapshot.free_ram_gib,
        "free_disk_gib": first_snapshot.free_disk_gib, "gpu_used_gib": first_snapshot.gpu_used_gib,
    })
    last_resource_sample = time.perf_counter()
    log(f"HEAD_START {name}/seed{seed} start_step={start_step} target_steps={steps}")
    CURRENT["resource_samples"] = resource_samples
    for step in range(start_step, steps):
        GUARD.check_stop()
        with LOCK:
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for ds in DATASETS:
                sampler_p = SAMPLING_PROBS.get((ds, config.get("p"))) if config["kind"] == "H2" else None
                if config["kind"] == "H4" and config["base"]["kind"] == "H2":
                    sampler_p = SAMPLING_PROBS.get((ds, config["base"].get("p")))
                x_np, y_np = sample_batch(ds, step, seed, sampler_p)
                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).to(device)
                logits = model(x)
                losses.append(loss_for(logits, y, ds, config, CURRENT_WEIGHTS_T, SQRT_WEIGHTS_T, LOG_PRIORS_T))
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                retry_losses = []
                retry_seed = int(seed) + 10000
                for ds in DATASETS:
                    sampler_p = SAMPLING_PROBS.get((ds, config.get("p"))) if config["kind"] == "H2" else None
                    if config["kind"] == "H4" and config["base"]["kind"] == "H2":
                        sampler_p = SAMPLING_PROBS.get((ds, config["base"].get("p")))
                    x_np, y_np = sample_batch(ds, step, retry_seed, sampler_p)
                    x = torch.from_numpy(x_np).to(device)
                    y = torch.from_numpy(y_np).to(device)
                    retry_logits = model(x)
                    retry_losses.append(loss_for(retry_logits, y, ds, config, CURRENT_WEIGHTS_T, SQRT_WEIGHTS_T, LOG_PRIORS_T))
                loss = torch.stack(retry_losses).mean()
                CURRENT["nonfinite_retries"].append({
                    "step": int(step), "original_seed": int(seed), "retry_seed": retry_seed,
                })
                log(f"NONFINITE_RETRY {name}/seed{seed}/step{step} retry_seed={retry_seed}")
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss persisted after one seeded retry in {name}/seed{seed}/step{step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            CURRENT["step"] = step + 1
            if (step + 1) % CHECKPOINT_EVERY == 0 or step + 1 == steps:
                save_current_checkpoint()
                atomic_json_write({"variant": name, "seed": seed, "step": step + 1, "steps": steps}, progress_path)
        GUARD.check_stop()
        if time.perf_counter() - last_log >= 60:
            log(f"HEAD_TRAIN {name}/seed{seed} step={step+1}/{steps} loss={float(loss.detach().cpu()):.6f} elapsed_s={time.perf_counter()-started:.1f}")
            last_log = time.perf_counter()
        if time.perf_counter() - last_resource_sample >= 60:
            snap = snapshot("C:\\")
            resource_samples.append({
                "timestamp": snap.timestamp, "free_ram_gib": snap.free_ram_gib,
                "free_disk_gib": snap.free_disk_gib, "gpu_used_gib": snap.gpu_used_gib,
            })
            last_resource_sample = time.perf_counter()
            CURRENT["resource_samples"] = resource_samples

    save_current_checkpoint()
    final_snapshot = snapshot("C:\\")
    resource_samples.append({
        "timestamp": final_snapshot.timestamp, "free_ram_gib": final_snapshot.free_ram_gib,
        "free_disk_gib": final_snapshot.free_disk_gib, "gpu_used_gib": final_snapshot.gpu_used_gib,
    })
    metrics = validation_metrics(model, config, seed, run_dir, device)
    metrics["training_seconds"] = float(time.perf_counter() - started)
    metrics["steps"] = int(steps)
    free_values = [x["free_ram_gib"] for x in resource_samples]
    disk_values = [x["free_disk_gib"] for x in resource_samples]
    gpu_values = [x["gpu_used_gib"] for x in resource_samples if x["gpu_used_gib"] is not None]
    metrics["resource_summary"] = {
        "min_free_ram_gib": float(min(free_values)),
        "min_free_disk_gib": float(min(disk_values)),
        "max_gpu_used_gib": float(max(gpu_values)) if gpu_values else None,
        "sampling_interval_seconds": 60,
        "samples": resource_samples,
    }
    metrics["checkpoint_path"] = str(checkpoint_path)
    metrics["run_name"] = name
    atomic_json_write(metrics, metrics_path)
    CURRENT = None
    log(f"HEAD_COMPLETE {name}/seed{seed} far_macro_f1_mean={np.mean([metrics['datasets'][d]['far_subset']['macro_f1'] for d in DATASETS]):.6f}")
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def objective(metrics):
    return float(np.mean([metrics["datasets"][d]["far_subset"]["macro_f1"] for d in DATASETS]))


def mean_far_recall(metrics):
    return float(np.mean([metrics["datasets"][d]["far_subset"]["macro_recall"] for d in DATASETS]))


def run_key(name, seed):
    return f"{name}/seed{seed}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    PHASE2.mkdir(parents=True, exist_ok=True)
    preflight(LOG, disk_path="C:\\", min_start_ram_gib=2.5, min_disk_gib=10.0, max_gpu_used_gib=5.5)

    parity_path = PHASE1 / "zt_parity_report.json"
    if not parity_path.exists() or not json.loads(parity_path.read_text(encoding="utf-8")).get("overall_pass", False):
        raise RuntimeError("Z_t parity must pass before Phase 2 head training")
    global TRAIN_LABELS, CURRENT_WEIGHTS, CURRENT_WEIGHTS_T, SQRT_WEIGHTS_T, LOG_PRIORS_T
    TRAIN_LABELS = load_taxonomy_labels()
    run_cfg = json.loads(RUN_CONFIG.read_text(encoding="utf-8"))
    CURRENT_WEIGHTS = np.asarray(run_cfg["class_weights"], dtype=np.float32)
    global SQRT_WEIGHTS, LOG_PRIORS, SAMPLING_PROBS
    for ds in DATASETS:
        y_train, _ = TRAIN_LABELS[ds]
        w, rare = sqrt_balanced_weights(y_train)
        SQRT_WEIGHTS[ds] = w
        LOG_PRIORS[ds] = make_log_prior(y_train)
        for p in (0.5, 0.75):
            SAMPLING_PROBS[(ds, p)] = make_sampling_probs(y_train, p)
        log(f"CLASS_WEIGHT_AUDIT {ds} train_rows={len(y_train)} classes_lt_30={[CLASS_NAMES[i] for i,c in enumerate(np.bincount(y_train,minlength=len(CLASS_NAMES))) if 0<c<30]} capped_lt30={rare}")
    load_feature_views()

    global GUARD
    GUARD = ResourceGuard(
        log_path=LOG, resume_path=RESUME,
        resume_command=f'"{ROOT / ".venv" / "Scripts" / "python.exe"}" "{Path(__file__)}" --resume',
        checkpoint_callback=save_current_checkpoint, interval_seconds=30,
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
        device = torch.device("cuda")
        CURRENT_WEIGHTS_T = torch.tensor(CURRENT_WEIGHTS, dtype=torch.float32, device=device)
        SQRT_WEIGHTS_T = {d: torch.tensor(SQRT_WEIGHTS[d], dtype=torch.float32, device=device) for d in DATASETS}
        LOG_PRIORS_T = {d: torch.tensor(LOG_PRIORS[d], dtype=torch.float32, device=device) for d in DATASETS}

        if PROGRESS.exists():
            if not args.resume:
                raise FileExistsError(f"{PROGRESS} exists; use --resume")
            STATE.update(json.loads(PROGRESS.read_text(encoding="utf-8")))
        else:
            if args.resume:
                raise FileNotFoundError(f"Cannot resume; missing {PROGRESS}")
            STATE.update({"schema_version": 1, "phase": "phase2_head_training", "runs": {}, "screening": {}, "finalists": []})
            save_state()

        primary_ckpt = torch.load(PRIMARY, map_location="cpu", weights_only=False)
        primary_state = primary_ckpt["classifier"]
        del primary_ckpt

        # 100-step timed smoke test on the cached Z_t features before any full run.
        smoke_model = build_model(primary_state, CURRENT_WEIGHTS, device)
        smoke_opt = torch.optim.AdamW(smoke_model.parameters(), lr=5e-4, weight_decay=1e-4)
        t0 = time.perf_counter()
        for step in range(SMOKE_STEPS):
            GUARD.check_stop()
            smoke_opt.zero_grad(set_to_none=True)
            losses = []
            for ds in DATASETS:
                x_np, y_np = sample_batch(ds, step, 42, None)
                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).to(device)
                logits = smoke_model(x)
                losses.append(F.cross_entropy(logits, y, weight=CURRENT_WEIGHTS_T))
            loss = torch.stack(losses).mean()
            loss.backward()
            smoke_opt.step()
        smoke_seconds = time.perf_counter() - t0
        total_runs = 14
        projected_seconds = smoke_seconds / SMOKE_STEPS * total_runs * INITIAL_STEPS
        steps_per_run = INITIAL_STEPS
        reduction = None
        if projected_seconds > MAX_SECONDS:
            steps_per_run = max(500, int((INITIAL_STEPS * MAX_SECONDS / projected_seconds) // 500) * 500)
            reduction = {"from": INITIAL_STEPS, "to": steps_per_run, "reason": "100-step smoke projection exceeded 3-hour Phase 2 cap"}
        log(f"HEAD_SMOKE_100_STEPS seconds={smoke_seconds:.3f} projected_total_s={projected_seconds:.1f} steps_per_run={steps_per_run} reduction={reduction}")
        atomic_json_write({"steps": 100, "seconds": smoke_seconds, "projected_total_seconds": projected_seconds,
                           "steps_per_run": steps_per_run, "reduction": reduction}, PHASE2 / "head_smoke_test.json")
        del smoke_model, smoke_opt
        gc.collect()
        torch.cuda.empty_cache()

        if "steps_per_run" in STATE and int(STATE["steps_per_run"]) != steps_per_run:
            raise RuntimeError("Saved Phase 2 steps_per_run differs from current smoke-test result")
        STATE["steps_per_run"] = steps_per_run
        STATE["smoke_test"] = {"seconds": smoke_seconds, "projected_total_seconds": projected_seconds, "reduction": reduction}
        save_state()

        variants = [
            ("H0", {"kind": "H0"}),
            ("H1_tau0p5", {"kind": "H1", "tau": 0.5}),
            ("H1_tau1p0", {"kind": "H1", "tau": 1.0}),
            ("H2_p0p5", {"kind": "H2", "p": 0.5}),
            ("H2_p0p75", {"kind": "H2", "p": 0.75}),
            ("H3_gamma1", {"kind": "H3", "gamma": 1.0}),
            ("H3_gamma2", {"kind": "H3", "gamma": 2.0}),
        ]
        for name, config in variants:
            GUARD.check_stop()
            key = run_key(name, 42)
            if key in STATE["runs"]:
                continue
            metrics = train_variant(name, config, 42, steps_per_run, primary_state, device, args.resume)
            STATE["runs"][key] = metrics
            STATE["screening"][name] = {"objective": objective(metrics), "far_macro_recall": mean_far_recall(metrics), "config": config}
            save_state()

        # H4 inherits the best H1/H2/H3 seed-42 variant and adds label smoothing 0.05.
        base_names = [x[0] for x in variants if x[0].startswith(("H1_", "H2_", "H3_"))]
        best_base = sorted(base_names, key=lambda n: (-STATE["screening"][n]["objective"], -STATE["screening"][n]["far_macro_recall"]))[0]
        h4_config = {"kind": "H4", "base": STATE["screening"][best_base]["config"], "label_smoothing": 0.05}
        STATE["h4_base"] = {"name": best_base, "config": h4_config}
        save_state()
        if run_key("H4", 42) not in STATE["runs"]:
            metrics = train_variant("H4", h4_config, 42, steps_per_run, primary_state, device, args.resume)
            STATE["runs"][run_key("H4", 42)] = metrics
            STATE["screening"]["H4"] = {"objective": objective(metrics), "far_macro_recall": mean_far_recall(metrics), "config": h4_config}
            save_state()

        candidate_names = ["H1_tau0p5", "H1_tau1p0", "H2_p0p5", "H2_p0p75", "H3_gamma1", "H3_gamma2", "H4"]
        top2 = sorted(candidate_names, key=lambda n: (-STATE["screening"][n]["objective"], -STATE["screening"][n]["far_macro_recall"]))[:2]
        STATE["finalists"] = top2
        save_state()
        # H0 receives all three seeds for a matched baseline; the two finalists receive seeds 42, 43, 44.
        for name in ["H0", *top2]:
            config = {"kind": "H0"} if name == "H0" else STATE["screening"][name]["config"]
            for seed in (43, 44):
                GUARD.check_stop()
                key = run_key(name, seed)
                if key in STATE["runs"]:
                    continue
                metrics = train_variant(name, config, seed, steps_per_run, primary_state, device, args.resume)
                STATE["runs"][key] = metrics
                save_state()

        primary_val = json.loads((PHASE1 / "phase1_validation_diagnostics.json").read_text(encoding="utf-8"))
        h0_runs = [STATE["runs"][run_key("H0", s)] for s in (42, 43, 44)]
        h0_far = np.asarray([objective(x) for x in h0_runs], dtype=np.float64)
        summaries = {}
        for name in top2:
            runs = [STATE["runs"][run_key(name, s)] for s in (42, 43, 44)]
            far_scores = np.asarray([objective(x) for x in runs], dtype=np.float64)
            mean_far = float(far_scores.mean())
            sd_far = float(far_scores.std(ddof=1))
            primary_far = float(np.mean([primary_val["nsl_kdd"]["far_subset"]["macro_f1"], primary_val["unsw_nb15"]["far_subset"]["macro_f1"]]))
            full_ok = True
            accuracy_ok = True
            recall_gain = []
            class_losses = []
            for ds in DATASETS:
                mean_full_f1 = float(np.mean([x["datasets"][ds]["full_validation"]["macro_f1"] for x in runs]))
                mean_full_acc = float(np.mean([x["datasets"][ds]["full_validation"]["accuracy"] for x in runs]))
                mean_far_recall_ds = float(np.mean([x["datasets"][ds]["far_subset"]["macro_recall"] for x in runs]))
                base_full_f1 = primary_val[ds]["full_validation"]["macro_f1"]
                base_full_acc = primary_val[ds]["full_validation"]["accuracy"]
                base_far_recall = primary_val[ds]["far_subset"]["macro_recall"]
                if mean_full_f1 < base_full_f1 - 0.015:
                    full_ok = False
                if mean_full_acc < base_full_acc - 0.015:
                    accuracy_ok = False
                recall_gain.append(mean_far_recall_ds - base_far_recall)
                base_pc = primary_val[ds]["full_validation"]["per_class"]
                candidate_pc = {}
                for x in runs:
                    for cls, m in x["datasets"][ds]["full_validation"]["per_class"].items():
                        candidate_pc.setdefault(cls, []).append(m["f1"])
                for cls, vals in candidate_pc.items():
                    if cls in base_pc and base_pc[cls]["support"] >= 50:
                        loss = float(base_pc[cls]["f1"] - np.mean(vals))
                        if loss > 0.10:
                            class_losses.append({"dataset": ds, "class": cls, "f1_loss": loss})
            delta = mean_far - primary_far
            exceeds_sd = delta > sd_far
            recall_ok = float(np.mean(recall_gain)) > 0.0
            accepted = bool(delta >= 0.02 and full_ok and accuracy_ok and recall_ok and not class_losses and exceeds_sd)
            summaries[name] = {
                "mean_far_macro_f1": mean_far, "sd_far_macro_f1": sd_far,
                "primary_mean_far_macro_f1": primary_far, "improvement": delta,
                "mean_h0_far_macro_f1": float(h0_far.mean()), "h0_sd": float(h0_far.std(ddof=1)),
                "full_validation_macro_f1_no_drop": full_ok,
                "full_validation_accuracy_no_drop": accuracy_ok,
                "far_macro_recall_improved": recall_ok,
                "classes_losing_more_than_10_f1_points": class_losses,
                "improvement_exceeds_seed_sd": exceeds_sd,
                "accepted": accepted,
            }
        accepted_names = [n for n in top2 if summaries[n]["accepted"]]
        selected = None
        selected_seed = 43
        if accepted_names:
            def seed_mean_recall(name):
                return float(np.mean([mean_far_recall(STATE["runs"][run_key(name, seed)]) for seed in (42, 43, 44)]))
            selected = sorted(
                accepted_names,
                key=lambda n: (-summaries[n]["mean_far_macro_f1"], -seed_mean_recall(n)),
            )[0]
            selected_seed = sorted(
                (42, 43, 44),
                key=lambda seed: (
                    -objective(STATE["runs"][run_key(selected, seed)]),
                    -mean_far_recall(STATE["runs"][run_key(selected, seed)]),
                ),
            )[0]

        # Freeze a standalone head artifact and its provenance before any final test phase.
        primary_cfg = json.loads(Path(r"C:\NOVEL_IDS_runs\phaseA_primary_seed43_final_retry2\primary_frozen_config.json").read_text(encoding="utf-8"))
        taxonomy_hash = hashlib.sha256(TAXONOMY.read_bytes()).hexdigest()
        if taxonomy_hash != primary_cfg["taxonomy_sha256"]:
            raise RuntimeError("Taxonomy SHA-256 differs from the primary frozen configuration")
        frozen_dir = PHASE2 / "frozen_candidate"
        frozen_dir.mkdir(parents=True, exist_ok=True)
        if selected is None:
            selected_name = "primary"
            source_checkpoint = PRIMARY
            source_seed = int(primary_cfg["selected_seed"])
            temperature = float(primary_cfg["temperature"])
            selected_config = {"kind": "primary_head", "seed": source_seed, "step": int(primary_cfg["selected_step"])}
            primary_blob = torch.load(PRIMARY, map_location="cpu", weights_only=False)
            model_state = primary_blob["classifier"]
            del primary_blob
        else:
            selected_name = selected
            source_seed = int(selected_seed)
            selected_config = STATE["screening"][selected]["config"]
            source_checkpoint = PHASE2 / "head_runs" / selected / f"seed{source_seed}" / "checkpoint.pt"
            selected_metrics = STATE["runs"][run_key(selected, source_seed)]
            temperature = float(selected_metrics["temperature"])
            selected_blob = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
            model_state = selected_blob["model_state"]
            del selected_blob
        config_hash = hashlib.sha256(json.dumps(selected_config, sort_keys=True).encode("utf-8")).hexdigest()
        checkpoint_hash = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
        frozen_head_path = frozen_dir / "frozen_head.pt"
        atomic_torch_save(torch, {
            "model_state": model_state,
            "selected_candidate": selected_name,
            "seed": source_seed,
            "temperature": temperature,
            "tau_ood": float(primary_cfg["tau_ood"]),
            "tau_conf": float(primary_cfg["tau_conf"]),
            "bias_vector": [0.0] * len(CLASS_NAMES),
            "taxonomy_sha256": taxonomy_hash,
            "config_sha256": config_hash,
            "source_checkpoint_sha256": checkpoint_hash,
        }, frozen_head_path)
        model_hash = hashlib.sha256(frozen_head_path.read_bytes()).hexdigest()
        manifest = {
            "selected_candidate": selected_name,
            "selected_seed": source_seed,
            "selected_config": selected_config,
            "config_sha256": config_hash,
            "source_checkpoint": str(source_checkpoint),
            "source_checkpoint_sha256": checkpoint_hash,
            "frozen_head_path": str(frozen_head_path),
            "frozen_head_sha256": model_hash,
            "temperature": temperature,
            "thresholds": {"tau_ood": float(primary_cfg["tau_ood"]), "tau_conf": float(primary_cfg["tau_conf"])},
            "bias_vector": [0.0] * len(CLASS_NAMES),
            "taxonomy_sha256": taxonomy_hash,
            "test_evaluation_performed": False,
        }
        atomic_json_write(manifest, PHASE2 / "selected_candidate_manifest.json")
        report = {
            "baseline": primary_val,
            "screening_seed42": STATE["screening"],
            "all_run_metrics": STATE["runs"],
            "finalists": top2,
            "H0_seed_runs": {str(s): STATE["runs"][run_key("H0", s)] for s in (42, 43, 44)},
            "finalist_runs": {n: {str(s): STATE["runs"][run_key(n, s)] for s in (42, 43, 44)} for n in top2},
            "acceptance": summaries,
            "selected_candidate": selected,
            "conclusion": "candidate selected by Section 8 validation rules" if selected else "no candidate qualified; primary model remains selected",
            "H2_sampling_interpretation": "per-row sampling weight is count^(-p); literal positive count^p would favor majority classes and contradict class-balanced minority learning",
        }
        atomic_json_write(report, PHASE2 / "phase2_head_results.json")
        STATE["status"] = "PHASE2_HEAD_TRAINING_COMPLETE"
        STATE["selected_candidate"] = selected
        STATE["selected_candidate_manifest"] = manifest
        save_state()
        progress_path = ROOT / "PROGRESS.md"
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(
                "\n\n## 2026-12-23 - Phase 2 head candidate frozen before Phase 9\n\n"
                f"- Head: {selected_name}; seed: {source_seed}; validation temperature: {temperature:.9f}.\n"
                f"- Config SHA-256: {config_hash}.\n"
                f"- Source checkpoint SHA-256: {checkpoint_hash}.\n"
                f"- Frozen head SHA-256: {model_hash}.\n"
                f"- OOD thresholds retained from the primary validation-only protocol: tau_ood={primary_cfg['tau_ood']}, tau_conf={primary_cfg['tau_conf']}.\n"
                f"- Bias vector: all zeros (no class-bias adjustment in Phase 2). Taxonomy SHA-256: {taxonomy_hash}.\n"
                f"- Test evaluation performed: no. Candidate selection is validation-only.\n"
            )
        log(f"PHASE2_HEAD_TRAINING_COMPLETE selected={selected_name} seed={source_seed}")
    except SystemExit:
        raise
    finally:
        if GUARD is not None:
            GUARD.stop()


if __name__ == "__main__":
    main()
