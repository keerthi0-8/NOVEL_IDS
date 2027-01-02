from __future__ import annotations
import argparse, csv, json
from pathlib import Path

def main() -> int:
    ap = argparse.ArgumentParser(description="Create a compact 35-run Task 1 Stage 7 CSV summary.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = []
    for run in payload.get("stage7_runs", []):
        val = run.get("last_validation", {})
        datasets = val.get("datasets", {}) if isinstance(val, dict) else {}
        nsl = datasets.get("nsl_kdd", {})
        unsw = datasets.get("unsw_nb15", {})
        rows.append({
            "root": run.get("root"), "run": run.get("path"), "seed": run.get("seed"),
            "lambda_coral": run.get("lambda_coral"),
            "steps_completed": run.get("steps_completed"),
            "best_step": run.get("best_step"),
            "best_validation_macro_f1": run.get("best_validation_macro_f1"),
            "last_mean_macro_f1": val.get("mean_macro_f1"),
            "nsl_accuracy": nsl.get("accuracy"), "nsl_macro_f1": nsl.get("macro_f1"),
            "nsl_weighted_f1": nsl.get("weighted_f1"),
            "unsw_accuracy": unsw.get("accuracy"), "unsw_macro_f1": unsw.get("macro_f1"),
            "unsw_weighted_f1": unsw.get("weighted_f1"),
            "sha256": run.get("sha256")
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["run"]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "output": str(args.output)}, indent=2))
    if len(rows) != 35:
        raise SystemExit(f"Expected 35 Stage 7 runs, found {len(rows)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
