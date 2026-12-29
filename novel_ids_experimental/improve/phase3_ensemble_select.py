from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml
import sys
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(r"C:\NOVEL_IDS_runs\improve_20261223")
PHASE1 = OUT / "phase1"
PHASE2 = OUT / "phase2"
PHASE3 = OUT / "phase3"
TAXONOMY = ROOT / "config" / "taxonomy_unified.yaml"
VALIDATION_NPZ = Path(r"C:\NOVEL_IDS_runs\phaseE_validation_repro_20261126\validation_distributions.npz")
PRIMARY_CONFIG = Path(r"C:\NOVEL_IDS_runs\phaseA_primary_seed43_final_retry2\primary_frozen_config.json")
DATASETS = ("nsl_kdd", "unsw_nb15")
SEEDS = (43, 44, 45)
VARIANTS = ("G1", "G2")
CLASS_NAMES = list(yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))["classes"])
PROBS = PHASE3 / "probabilities"
sys.path.insert(0, str(ROOT / "scripts"))
import resource_guard as _resource_guard
_original_heavy_processes = _resource_guard.heavy_processes
def _phase3_select_heavy_processes():
    return [p for p in _original_heavy_processes()
            if not ("phase3_ensemble_select" in str(p.get("command", "")).lower()
                    and float(p.get("ram_mb") or 0.0) < 512.0)]
_resource_guard.heavy_processes = _phase3_select_heavy_processes
from resource_guard import preflight, atomic_json_write
LOG = PHASE3 / "phase3_ensemble_select.log"

def metrics_block(y_true: np.ndarray, probs: np.ndarray, indices: np.ndarray | None = None):
    if indices is None:
        indices = np.arange(len(y_true))
    yt, pp = y_true[indices], probs[indices]
    pred = pp.argmax(axis=1)
    labels = np.unique(yt)
    precision, recall, f1, support = precision_recall_fscore_support(
        yt, pred, labels=labels, zero_division=0
    )
    per_class = {
        CLASS_NAMES[int(cls)]: {"precision": float(precision[i]), "recall": float(recall[i]),
                                "f1": float(f1[i]), "support": int(support[i])}
        for i, cls in enumerate(labels)
    }
    return {"rows": int(len(yt)), "accuracy": float(accuracy_score(yt, pred)),
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "weighted_f1": float(f1_score(yt, pred, average="weighted", zero_division=0)),
            "per_class": per_class}

def load_validation():
    z = np.load(VALIDATION_NPZ, allow_pickle=False)
    result = {}
    for ds in DATASETS:
        labels = np.asarray(z[f"{ds}_labels"], dtype=np.int64)
        neural = np.asarray(z[f"{ds}_probabilities"], dtype=np.float64)
        ood = np.asarray(z[f"{ds}_ood_scores"], dtype=np.float64)
        far = np.load(PHASE1 / "features" / ds / "validation" / "far_subset_indices.npy", allow_pickle=False)
        if neural.shape != (len(labels), len(CLASS_NAMES)) or len(ood) != len(labels):
            raise RuntimeError(f"{ds}: saved validation probability/label/OOD shapes mismatch")
        result[ds] = {"labels": labels, "neural": neural, "ood_scores": ood, "far": far}
    return result

def load_hgb_probs(ds: str, variant: str, expected_rows: int):
    result = {}
    for seed in SEEDS:
        path = PROBS / ds / variant / f"seed{seed}_validation_probabilities.npy"
        probs = np.load(path, mmap_mode="r")
        if probs.shape != (expected_rows, len(CLASS_NAMES)):
            raise RuntimeError(f"{ds}/{variant}/seed{seed}: probability shape mismatch {probs.shape}")
        if not np.isfinite(probs).all() or np.any(probs < 0):
            raise RuntimeError(f"{ds}/{variant}/seed{seed}: invalid probabilities")
        row_sums = np.asarray(probs.sum(axis=1), dtype=np.float64)
        if not np.allclose(row_sums, 1.0, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"{ds}/{variant}/seed{seed}: probabilities do not sum to one")
        result[seed] = probs
    return result

def fit_global_temperature(probabilities: dict[str, np.ndarray], validation: dict) -> float:
    logits, labels = [], []
    for ds in DATASETS:
        p = np.clip(probabilities[ds], 1e-8, 1.0)
        logits.append(np.log(p))
        labels.append(validation[ds]["labels"])
    x = np.concatenate(logits, axis=0)
    y = np.concatenate(labels, axis=0)
    def nll(log_t):
        t = float(np.exp(log_t))
        calibrated = softmax(x / t, axis=1)
        return float(-np.log(np.clip(calibrated[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    fit = minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded",
                          options={"xatol": 1e-5, "maxiter": 100})
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError("Global validation temperature optimization failed")
    return float(np.exp(fit.x))

def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.log(np.clip(probabilities, 1e-8, 1.0)) / temperature, axis=1)

def mean_metrics(probabilities: dict[str, np.ndarray], validation: dict):
    result = {}
    for ds in DATASETS:
        y, far = validation[ds]["labels"], validation[ds]["far"]
        result[ds] = {
            "full_validation": metrics_block(y, probabilities[ds]),
            "far_validation": metrics_block(y, probabilities[ds], far),
        }
    mean_far_f1 = float(np.mean([result[d]["far_validation"]["macro_f1"] for d in DATASETS]))
    mean_far_recall = float(np.mean([result[d]["far_validation"]["macro_recall"] for d in DATASETS]))
    return result, mean_far_f1, mean_far_recall

def tune_ensemble_weight(ds: str, variant: str, validation: dict, hgb_by_seed: dict):
    y, far = validation[ds]["labels"], validation[ds]["far"]
    neural = validation[ds]["neural"]
    scores = []
    for alpha in np.round(np.arange(0.0, 1.0001, 0.1), 1):
        seed_far, seed_full = [], []
        for seed in SEEDS:
            hgb = np.asarray(hgb_by_seed[seed], dtype=np.float64)
            mix = (1.0 - alpha) * neural + alpha * hgb
            seed_far.append(metrics_block(y, mix, far)["macro_f1"])
            seed_full.append(metrics_block(y, mix)["macro_f1"])
        scores.append({"weight": float(alpha), "mean_far_macro_f1": float(np.mean(seed_far)),
                       "mean_full_macro_f1": float(np.mean(seed_full))})
    best_far = max(x["mean_far_macro_f1"] for x in scores)
    tied = [x for x in scores if abs(x["mean_far_macro_f1"] - best_far) <= 1e-12]
    best = sorted(tied, key=lambda x: -x["mean_full_macro_f1"])[0]
    return best, scores

def build_candidates(validation: dict):
    candidates = {}
    weight_search = {}
    for variant in VARIANTS:
        per_seed = {ds: load_hgb_probs(ds, variant, len(validation[ds]["labels"])) for ds in DATASETS}
        candidates[variant] = {ds: {seed: np.asarray(per_seed[ds][seed], dtype=np.float64)
                                    for seed in SEEDS} for ds in DATASETS}
        for ds in DATASETS:
            weight, grid = tune_ensemble_weight(ds, variant, validation, per_seed[ds])
            weight_search[f"E{1 if variant == 'G1' else 2}/{ds}"] = {
                "selected": weight, "grid": grid,
                "tie_break": "higher full-validation macro-F1",
            }
            neural = validation[ds]["neural"]
            candidates[f"E{1 if variant == 'G1' else 2}"] = candidates.get(
                f"E{1 if variant == 'G1' else 2}", {}
            )
            candidates[f"E{1 if variant == 'G1' else 2}"][ds] = {
                seed: (1.0 - weight["weight"]) * neural + weight["weight"] * candidates[variant][ds][seed]
                for seed in SEEDS
            }
    return candidates, weight_search

def evaluate_candidate(name: str, per_seed: dict, validation: dict):
    mean_raw = {ds: np.mean([per_seed[ds][s] for s in SEEDS], axis=0) for ds in DATASETS}
    temperature = fit_global_temperature(mean_raw, validation)
    mean_cal = {ds: apply_temperature(mean_raw[ds], temperature) for ds in DATASETS}
    seed_cal = {
        seed: {ds: apply_temperature(per_seed[ds][seed], temperature) for ds in DATASETS}
        for seed in SEEDS
    }
    metrics, mean_far_f1, mean_far_recall = mean_metrics(mean_cal, validation)
    seed_scores = []
    seed_details = {}
    for seed in SEEDS:
        ds_metrics, seed_far_f1, seed_far_recall = mean_metrics(seed_cal[seed], validation)
        seed_scores.append(seed_far_f1)
        seed_details[str(seed)] = {
            "mean_far_macro_f1": seed_far_f1, "mean_far_macro_recall": seed_far_recall,
            "datasets": ds_metrics,
        }
    return {
        "name": name, "temperature": temperature, "mean_probabilities": mean_cal,
        "seed_probabilities": seed_cal, "metrics": metrics,
        "mean_far_macro_f1": mean_far_f1, "mean_far_macro_recall": mean_far_recall,
        "seed_far_macro_f1": seed_scores,
        "seed_sd": float(np.std(seed_scores, ddof=1)),
        "seed_details": seed_details,
    }

def acceptance(candidate: dict, baseline_metrics: dict, baseline_far_f1: float,
               baseline_far_recall: float):
    delta = candidate["mean_far_macro_f1"] - baseline_far_f1
    full_ok, accuracy_ok = True, True
    class_losses = []
    recall_gains = []
    for ds in DATASETS:
        base = baseline_metrics[ds]
        cand = candidate["metrics"][ds]
        if cand["full_validation"]["macro_f1"] < base["full_validation"]["macro_f1"] - 0.015:
            full_ok = False
        if cand["full_validation"]["accuracy"] < base["full_validation"]["accuracy"] - 0.015:
            accuracy_ok = False
        recall_gains.append(cand["far_validation"]["macro_recall"] - base["far_validation"]["macro_recall"])
        base_pc = base["full_validation"]["per_class"]
        cand_pc = cand["full_validation"]["per_class"]
        for cls, base_m in base_pc.items():
            if base_m["support"] >= 50 and cls in cand_pc:
                loss = base_m["f1"] - cand_pc[cls]["f1"]
                if loss > 0.10:
                    class_losses.append({"dataset": ds, "class": cls, "f1_loss": float(loss)})
    recall_ok = float(np.mean(recall_gains)) > 0.0
    return {
        "improvement": float(delta), "primary_mean_far_macro_f1": float(baseline_far_f1),
        "primary_mean_far_macro_recall": float(baseline_far_recall),
        "seed_sd": candidate["seed_sd"],
        "far_macro_f1_gain_at_least_2pp": bool(delta >= 0.02),
        "full_validation_macro_f1_no_drop": bool(full_ok),
        "full_validation_accuracy_no_drop": bool(accuracy_ok),
        "far_macro_recall_improved": bool(recall_ok),
        "classes_losing_more_than_10_f1_points": class_losses,
        "improvement_exceeds_seed_sd": bool(delta > candidate["seed_sd"]),
        "accepted": bool(delta >= 0.02 and full_ok and accuracy_ok and recall_ok
                         and not class_losses and delta > candidate["seed_sd"]),
    }

def objective_with_bias(bias: np.ndarray, logits_by_ds: dict, validation: dict):
    far_scores, full_scores = [], []
    for ds in DATASETS:
        probs = softmax(logits_by_ds[ds] + bias[None, :], axis=1)
        y, far = validation[ds]["labels"], validation[ds]["far"]
        pred = probs.argmax(axis=1)
        far_scores.append(float(f1_score(y[far], pred[far], labels=np.unique(y[far]),
                                         average="macro", zero_division=0)))
        full_scores.append(float(f1_score(y, pred, labels=np.unique(y),
                                           average="macro", zero_division=0)))
    return float(np.mean(far_scores) + 0.5 * np.mean(full_scores) - 0.002 * np.sum(bias * bias))

def class_bias_search(candidate: dict, validation: dict):
    logits_by_ds = {
        ds: np.log(np.clip(candidate["mean_probabilities"][ds], 1e-8, 1.0))
        for ds in DATASETS
    }
    bias = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    grid = np.round(np.arange(-2.0, 2.0001, 0.25), 2)
    trace = []
    for pass_no in range(1, 4):
        for cls in range(len(CLASS_NAMES)):
            best_value = float(bias[cls])
            best_score = objective_with_bias(bias, logits_by_ds, validation)
            for value in grid:
                trial = bias.copy()
                trial[cls] = float(value)
                score = objective_with_bias(trial, logits_by_ds, validation)
                if score > best_score + 1e-12:
                    best_score, best_value = score, float(value)
            bias[cls] = best_value
        trace.append({"pass": pass_no, "objective": objective_with_bias(bias, logits_by_ds, validation),
                      "bias": bias.tolist()})
    biased_mean = {ds: softmax(logits_by_ds[ds] + bias[None, :], axis=1) for ds in DATASETS}
    biased_seeds = {
        seed: {ds: softmax(np.log(np.clip(candidate["seed_probabilities"][seed][ds], 1e-8, 1.0))
                           + bias[None, :], axis=1) for ds in DATASETS}
        for seed in SEEDS
    }
    metrics, mean_far_f1, mean_far_recall = mean_metrics(biased_mean, validation)
    seed_scores = [mean_metrics(biased_seeds[s], validation)[1] for s in SEEDS]
    return {
        "bias": bias.tolist(), "trace": trace, "objective": objective_with_bias(bias, logits_by_ds, validation),
        "mean_probabilities": biased_mean, "seed_probabilities": biased_seeds,
        "metrics": metrics, "mean_far_macro_f1": mean_far_f1,
        "mean_far_macro_recall": mean_far_recall,
        "seed_far_macro_f1": seed_scores, "seed_sd": float(np.std(seed_scores, ddof=1)),
    }

def main():
    PHASE3.mkdir(parents=True, exist_ok=True)
    preflight(LOG, disk_path="C:\\\\", min_start_ram_gib=2.5,
              min_disk_gib=10.0, max_gpu_used_gib=5.5)
    hgb_state_path = PHASE3 / "phase3_hgb_progress.json"
    if not hgb_state_path.exists():
        raise FileNotFoundError("Phase 3 HGB progress state is missing")
    hgb_state = json.loads(hgb_state_path.read_text(encoding="utf-8"))
    if hgb_state.get("status") != "PHASE3_HGB_COMPLETE":
        raise RuntimeError("Phase 3 G1/G2 HGB models are not complete")
    validation = load_validation()
    baseline_metrics, baseline_far_f1, baseline_far_recall = mean_metrics(
        {ds: validation[ds]["neural"] for ds in DATASETS}, validation
    )
    candidates_raw, weight_search = build_candidates(validation)
    candidate_results = {}
    candidate_objects = {}
    for name in ("G1", "G2", "E1", "E2"):
        evaluated = evaluate_candidate(name, candidates_raw[name], validation)
        gate = acceptance(evaluated, baseline_metrics, baseline_far_f1, baseline_far_recall)
        candidate_results[name] = {
            "temperature": evaluated["temperature"],
            "metrics": evaluated["metrics"],
            "mean_far_macro_f1": evaluated["mean_far_macro_f1"],
            "mean_far_macro_recall": evaluated["mean_far_macro_recall"],
            "seed_far_macro_f1": evaluated["seed_far_macro_f1"],
            "seed_sd": evaluated["seed_sd"],
            "acceptance_before_bias": gate,
            "seed_details": evaluated["seed_details"],
        }
        candidate_objects[name] = evaluated
        for ds in DATASETS:
            save_npy = PHASE3 / "candidate_probabilities" / name / f"{ds}_mean_calibrated.npy"
            save_npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(save_npy, evaluated["mean_probabilities"][ds], allow_pickle=False)

    # Only G1 and E1 are eligible for the schema-agnostic headline.
    # G2/E2 remain diagnostics/source-format ceilings and cannot be selected for shipping.
    eligible_candidates = ("G1", "E1")
    ranked = sorted(
        eligible_candidates,
        key=lambda name: (
            -candidate_objects[name]["mean_far_macro_f1"],
            -candidate_objects[name]["mean_far_macro_recall"],
        ),
    )
    preaccepted = [name for name in ranked if candidate_results[name]["acceptance_before_bias"]["accepted"]]
    best_name = preaccepted[0] if preaccepted else ranked[0]
    best = candidate_objects[best_name]
    biased = class_bias_search(best, validation)
    biased_candidate = {
        "name": best_name, "temperature": best["temperature"],
        "metrics": biased["metrics"],
        "mean_far_macro_f1": biased["mean_far_macro_f1"],
        "mean_far_macro_recall": biased["mean_far_macro_recall"],
        "seed_far_macro_f1": biased["seed_far_macro_f1"],
        "seed_sd": biased["seed_sd"],
    }
    post_bias_gate = acceptance(
        biased_candidate, baseline_metrics, baseline_far_f1, baseline_far_recall
    )
    pre_bias_gate = candidate_results[best_name]["acceptance_before_bias"]
    bias_applied = bool(post_bias_gate["accepted"])
    if bias_applied:
        selected = best_name
        selected_probs = biased["mean_probabilities"]
        final_bias = biased["bias"]
        final_acceptance = post_bias_gate
    elif pre_bias_gate["accepted"]:
        selected = best_name
        selected_probs = best["mean_probabilities"]
        final_bias = [0.0] * len(CLASS_NAMES)
        final_acceptance = pre_bias_gate
    else:
        selected = "primary"
        selected_probs = {ds: validation[ds]["neural"] for ds in DATASETS}
        final_bias = [0.0] * len(CLASS_NAMES)
        final_acceptance = None
    primary_cfg = json.loads(PRIMARY_CONFIG.read_text(encoding="utf-8"))
    frozen_head_manifest = json.loads(
        (PHASE2 / "selected_candidate_manifest.json").read_text(encoding="utf-8")
    )
    taxonomy_hash = hashlib.sha256(TAXONOMY.read_bytes()).hexdigest()
    primary_hash = hashlib.sha256(Path(frozen_head_manifest["source_checkpoint"]).read_bytes()).hexdigest()
    frozen_hash = hashlib.sha256(Path(frozen_head_manifest["frozen_head_path"]).read_bytes()).hexdigest()
    if frozen_head_manifest["selected_candidate"] != "primary":
        raise RuntimeError("Phase 3 neural reference must be the frozen primary Phase 2 head")
    if primary_hash != frozen_head_manifest["source_checkpoint_sha256"]:
        raise RuntimeError("Primary source checkpoint hash mismatch")
    if frozen_hash != frozen_head_manifest["frozen_head_sha256"]:
        raise RuntimeError("Frozen Phase 2 head hash mismatch")
    if taxonomy_hash != frozen_head_manifest["taxonomy_sha256"]:
        raise RuntimeError("Taxonomy hash mismatch")
    ood_scores = np.concatenate([validation[d]["ood_scores"] for d in DATASETS])
    tau_ood_p95 = float(np.quantile(ood_scores, 0.95))
    proposed_tau_conf = float(np.quantile(
        np.concatenate([selected_probs[d].max(axis=1) for d in DATASETS]), 0.10
    ))
    final_probs = selected_probs
    if selected == "primary":
        final_temperature = float(frozen_head_manifest["temperature"])
        final_tau_conf = float(frozen_head_manifest["thresholds"]["tau_conf"])
    else:
        final_temperature = float(best["temperature"])
        # Never relax the frozen primary confidence threshold.
        final_tau_conf = max(
            float(frozen_head_manifest["thresholds"]["tau_conf"]),
            proposed_tau_conf,
        )
    final_tau_ood = max(
        float(frozen_head_manifest["thresholds"]["tau_ood"]),
        tau_ood_p95,
    )
    final_metrics, final_far_f1, final_far_recall = mean_metrics(final_probs, validation)
    final_dir = PHASE3 / "final_probabilities"
    final_dir.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        np.save(final_dir / f"{ds}_probabilities.npy", final_probs[ds], allow_pickle=False)

    report = {
        "phase": "Phase 3 G1/G2 HGB and E1/E2 ensembles",
        "baseline_primary": {
            "metrics": baseline_metrics, "mean_far_macro_f1": baseline_far_f1,
            "mean_far_macro_recall": baseline_far_recall,
            "temperature": float(frozen_head_manifest["temperature"]),
        },
        "hgb_models": hgb_state.get("models", {}),
        "ensemble_weight_search": weight_search,
        "candidate_results": candidate_results,
        "best_unbiased_candidate": best_name,
        "class_bias_search": {
            "bias": biased["bias"], "trace": biased["trace"],
            "objective": biased["objective"], "post_bias_metrics": biased["metrics"],
            "post_bias_mean_far_macro_f1": biased["mean_far_macro_f1"],
            "post_bias_mean_far_macro_recall": biased["mean_far_macro_recall"],
            "post_bias_seed_far_macro_f1": biased["seed_far_macro_f1"],
            "post_bias_seed_sd": biased["seed_sd"],
            "acceptance": post_bias_gate,
            "pre_bias_acceptance": pre_bias_gate,
            "bias_applied": bias_applied,
            "final_acceptance": final_acceptance,
            "search": {"range": [-2.0, 2.0], "step": 0.25, "passes": 3,
                       "objective": "mean_far_macro_f1 + 0.5*mean_full_macro_f1 - 0.002*sum(bias^2)"},
        },
        "selected_candidate": selected,
        "candidate_accepted": bool(selected != "primary"),
        "final_metrics": final_metrics,
        "final_mean_far_macro_f1": final_far_f1,
        "final_mean_far_macro_recall": final_far_recall,
        "calibration": {
            "global_temperature": final_temperature,
            "proposed_tau_conf_p10": proposed_tau_conf,
            "selected_tau_conf": final_tau_conf,
            "tau_ood_p95": tau_ood_p95,
            "selected_tau_ood": final_tau_ood if selected != "primary" else float(frozen_head_manifest["thresholds"]["tau_ood"]),
            "threshold_policy": "candidate thresholds are clamped not to fall below the frozen primary thresholds",
            "ood_detector_unchanged": True,
            "note": "The Z_t-based OOD score distribution is unchanged; tau_ood is its pooled validation 95th percentile.",
        },
        "hashes": {
            "primary_checkpoint_sha256": primary_hash,
            "taxonomy_sha256": taxonomy_hash,
            "phase2_frozen_head_sha256": frozen_head_manifest["frozen_head_sha256"],
        },
        "in_sample_caveat": "Training-row Z_t features are in-sample with respect to the frozen supervised representation/head training; HGB training scores are not unseen-data performance.",
        "independent_test_accessed": False,
        "phase6_representation_retraining": "skipped; Phase 1 raw-vs-Z_t gap was below 8 percentage points on both datasets",
        "conclusion": "Phase 3 candidate passed Section 8" if selected != "primary"
                     else "No Phase 3 candidate passed Section 8; retain the original primary model.",
    }
    report_path = PHASE3 / "phase3_ensemble_report.json"
    atomic_json_write(report, report_path)
    selection = {
        "selected_candidate": selected, "candidate_accepted": bool(selected != "primary"),
        "temperature": final_temperature, "tau_conf": final_tau_conf,
        "tau_ood": final_tau_ood if selected != "primary" else float(frozen_head_manifest["thresholds"]["tau_ood"]),
        "class_bias": final_bias,
        "ensemble_weights": {
            key: value["selected"]["weight"] for key, value in weight_search.items()
        },
        "hgb_model_hashes": {
            key: value["model_sha256"] for key, value in hgb_state.get("models", {}).items()
        },
        "candidate_type": "source-format-specific" if selected in ("G2", "E2") else "schema-agnostic",
        "primary_checkpoint": frozen_head_manifest["source_checkpoint"],
        "primary_checkpoint_sha256": primary_hash,
        "taxonomy_sha256": taxonomy_hash,
        "final_probabilities_dir": str(final_dir),
        "test_evaluation_performed": False,
    }
    atomic_json_write(selection, PHASE3 / "phase3_selection_manifest.json")
    print(f"PHASE3_SELECTION selected={selected} accepted={selected != 'primary'} "
          f"far_macro_f1={final_far_f1:.6f} far_macro_recall={final_far_recall:.6f}", flush=True)

if __name__ == "__main__":
    main()
