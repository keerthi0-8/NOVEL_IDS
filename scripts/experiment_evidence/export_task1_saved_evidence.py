from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_named(obj: Any, name: str, prefix: str = "$"):
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}"
            if key == name:
                yield path, value
            yield from find_named(value, name, path)
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from find_named(value, name, f"{prefix}[{index}]")


def compact_validation(value: Any) -> dict:
    if isinstance(value, list):
        value = value[-1] if value else {}
    if not isinstance(value, dict):
        return {}
    out = {}
    for key in ("mean_macro_f1", "validation_L_coral", "gate_mean", "step"):
        if key in value:
            out[key] = value[key]
    datasets = value.get("datasets")
    if isinstance(datasets, dict):
        out["datasets"] = {}
        for dataset, metrics in datasets.items():
            item = {k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1", "validation_rows")
                    if k in metrics}
            if isinstance(metrics.get("per_class"), dict):
                item["per_class_f1"] = {
                    cls: values.get("f1") for cls, values in metrics["per_class"].items()
                }
            out["datasets"][dataset] = item
    return out


def compact_result(path: Path, root: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {"path": str(path), "error": str(exc)}
    summary: dict[str, Any] = {
        "root": str(root),
        "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
        "sha256": sha256(path),
    }
    for key in ("seed", "lambda_coral", "steps_completed", "best_step",
                "best_validation_macro_f1", "elapsed_seconds"):
        if key in data:
            summary[key] = data[key]
    for key in ("validation_history", "best_validation", "heldout_ood_results"):
        if key in data:
            summary["last_validation" if key == "validation_history" else key] = compact_validation(data[key])
    for log_name in ("progress.log", "console.log"):
        log_path = path.parent / log_name
        if log_path.is_file():
            summary["log_path"] = str(log_path)
            summary["log_sha256"] = sha256(log_path)
            break
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Export Task 1 saved-result evidence without rerunning tests.")
    ap.add_argument("--results-json", type=Path, required=True)
    ap.add_argument("--stage7-runs-root", type=Path, action="append", default=[])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    result_path = args.results_json.resolve()
    result = json.loads(result_path.read_text(encoding="utf-8-sig"))
    matches = list(find_named(result, "test_only_attack_decisions"))
    nsl = {path: value for path, value in matches if ".nsl_kdd." in path}
    runs = []
    for root_arg in args.stage7_runs_root:
        root = root_arg.resolve()
        if not root.exists():
            continue
        for path in sorted(root.rglob("result.json")):
            runs.append(compact_result(path, root))

    payload = {
        "source_results_json": str(result_path),
        "source_sha256": sha256(result_path),
        "nsl_kdd_test_only_attack_decisions": nsl,
        "stage7_run_count": len(runs),
        "stage7_runs": runs,
        "warning": "Read-only extraction of saved evidence. This script does not rerun or reopen any test partition."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "nsl_paths": list(nsl), "stage7_run_count": len(runs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
