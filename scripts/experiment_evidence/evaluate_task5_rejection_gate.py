from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline


def score_metrics(y_true: np.ndarray, score: np.ndarray) -> dict:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return {"auroc": None, "aupr": None, "fpr95": None,
                "note": "Both known and held-out examples are required."}
    fpr, tpr, _ = roc_curve(y, s)
    ids = np.flatnonzero(tpr >= 0.95)
    return {"auroc": float(roc_auc_score(y, s)),
            "aupr": float(average_precision_score(y, s)),
            "fpr95": float(fpr[ids[0]]) if len(ids) else 1.0}


def decision_counts(mask: np.ndarray, rejected: np.ndarray,
                    prediction: np.ndarray, normal_label: str) -> dict:
    idx = np.asarray(mask, dtype=bool)
    rejected_n = idx & rejected
    accepted = idx & ~rejected
    normal = accepted & (prediction == normal_label)
    known_attack = accepted & (prediction != normal_label)
    return {
        "rows": int(idx.sum()),
        "Normal": int(normal.sum()),
        "Known_attack": int(known_attack.sum()),
        "Uncertain": 0,
        "Unfamiliar": int(rejected_n.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train HGB with one family excluded and evaluate the 95th-percentile confidence rejection gate.")
    ap.add_argument("--train-csv", type=Path, required=True)
    ap.add_argument("--known-validation-csv", type=Path, required=True)
    ap.add_argument("--evaluation-csv", type=str, action="append", required=True,
                    help="Repeat as DATASET=path.csv. All files must share the model's numeric feature schema.")
    ap.add_argument("--label-column", default="label")
    ap.add_argument("--family", required=True)
    ap.add_argument("--normal-label", default="Normal")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    train = pd.read_csv(args.train_csv)
    val = pd.read_csv(args.known_validation_csv)
    if args.label_column not in train or args.label_column not in val:
        raise ValueError("Label column missing from train or known validation CSV.")
    features = [c for c in train.columns if c != args.label_column]
    if set(features) != set(c for c in val.columns if c != args.label_column):
        raise ValueError("Training and known-validation feature schemas differ.")
    train = train.loc[train[args.label_column].astype(str) != args.family]
    if train.empty:
        raise ValueError("No training rows remain after excluding held-out family.")
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingClassifier(
            loss="log_loss", learning_rate=0.08, max_iter=300,
            max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=False, warm_start=False,
            random_state=args.seed, max_bins=255
        )
    )
    y_train = train[args.label_column].astype(str)
    counts = y_train.value_counts()
    active = counts[counts > 0]
    class_weights = np.sqrt(len(y_train) / (len(active) * active.astype(float)))
    floor = float(class_weights.min())
    class_weights = class_weights.clip(upper=floor * 20.0)
    class_weights = class_weights / np.average(class_weights, weights=active.values)
    sample_weight = y_train.map(class_weights).to_numpy(dtype=np.float32)
    model.fit(train[features], y_train,
              histgradientboostingclassifier__sample_weight=sample_weight)
    classes = list(model[-1].classes_)
    known_val = val.loc[val[args.label_column].astype(str) != args.family].copy()
    if known_val.empty:
        raise ValueError("Known validation split is empty after excluding held-out family.")
    known_prob = model.predict_proba(known_val[features])
    known_score = 1.0 - known_prob.max(axis=1)
    threshold = float(np.quantile(known_score, 0.95))

    outputs = {
        "protocol": "HGB leave-one-family-out; threshold is the 95th percentile of known-validation 1-max-probability only",
        "heldout_family": args.family, "seed": args.seed,
        "classes": classes, "features": features,
        "training_rows_after_exclusion": int(len(train)),
        "training_class_counts": {str(k): int(v) for k, v in counts.items()},
        "sample_weighting": "square-root inverse-frequency, capped at 20x the minimum active-class weight",
        "hgb_parameters": {"learning_rate": 0.08, "max_iter": 300, "max_leaf_nodes": 31,
                           "l2_regularization": 1.0, "early_stopping": False, "max_bins": 255,
                           "random_state": args.seed},
        "known_validation_rows": int(len(known_val)),
        "threshold": threshold,
        "known_validation_rejection_rate": float(np.mean(known_score > threshold)),
        "evaluations": {},
    }
    for spec in args.evaluation_csv:
        if "=" not in spec:
            raise ValueError("--evaluation-csv must be DATASET=path.csv")
        dataset, path_text = spec.split("=", 1)
        frame = pd.read_csv(Path(path_text))
        if args.label_column not in frame:
            raise ValueError(f"{dataset}: label column missing.")
        missing = sorted(set(features) - set(frame.columns))
        if missing:
            raise ValueError(f"{dataset}: missing feature columns: {missing}")
        y = frame[args.label_column].astype(str).to_numpy()
        probs = model.predict_proba(frame[features])
        score = 1.0 - probs.max(axis=1)
        rejected = score > threshold
        prediction = np.asarray(classes, dtype=object)[probs.argmax(axis=1)]
        held = y == args.family
        benign = y == args.normal_label
        known_attack = (~benign) & (~held)
        outputs["evaluations"][dataset] = {
            "rows": int(len(frame)),
            "rejection_rate_all": float(rejected.mean()) if len(rejected) else None,
            "removed_family_rows": int(held.sum()),
            "removed_family_rejection_rate": float(rejected[held].mean()) if held.any() else None,
            "benign_rows": int(benign.sum()),
            "benign_rejection_rate": float(rejected[benign].mean()) if benign.any() else None,
            "decision_counts": {
                "known_benign": decision_counts(benign, rejected, prediction, args.normal_label),
                "known_attack": decision_counts(known_attack, rejected, prediction, args.normal_label),
                "removed_family": decision_counts(held, rejected, prediction, args.normal_label),
            },
            "known_vs_removed_family_score_metrics": score_metrics(held.astype(int), score),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    log_path = args.output.with_suffix(".log")
    log_path.write_text(
        f"family={args.family}\nseed={args.seed}\nthreshold={threshold:.12g}\n"
        f"known_validation_rows={len(known_val)}\nevaluation_sets={','.join(outputs['evaluations'])}\n"
        f"result_json={args.output}\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "log": str(log_path),
                      "threshold": threshold, "evaluation_sets": list(outputs["evaluations"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
