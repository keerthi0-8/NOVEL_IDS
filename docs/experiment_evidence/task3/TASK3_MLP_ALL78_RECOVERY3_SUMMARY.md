# Task 3 — all-78 sparse MLP recovery 3

Status: all three seeds completed; `metrics.json` reports `COMPLETE`.

- CIC evaluation rows: 93,407
- Shared-family support: 80,743
- Nonshared support: 12,664
- Source training rows: 241,051
- Source validation rows: 58,073
- Exact CIC-to-source mappings: 3 (flow duration, source-to-destination bytes, destination-to-source bytes)
- Protocol and service remain unavailable; no substitute mapping was used.

| Seed | Best epoch | Source-validation macro-F1 | CIC shared-family macro-F1 | CIC shared-family accuracy |
|---:|---:|---:|---:|---:|
| 42 | 13 | 0.663391 | 0.291193 | 0.399081 |
| 43 | 15 | 0.650028 | 0.200034 | 0.279133 |
| 44 | 11 | 0.650979 | 0.205259 | 0.364775 |

Artifacts: three `.pt` checkpoints, `metrics.json`, and `task3_baseline_predictions.csv.gz` are present in `task3_mlp_all78_sparse_recovery3`.

Method caveats: CIC mapping is candidate and not approved; CIC results are diagnostic shared-family evaluation only. No independent source test partition was loaded. No OOD gate was applied, so accepted coverage is not applicable.

Finalization caveat: after writing the metrics and predictions, the runner exited with a `NameError` while trying to export an optional encoder bundle referencing `enc_common`, which was intentionally omitted in the memory-reduced all-78-only recovery. The metrics and prediction outputs were already written and verified; `baseline_encoders_and_schema.joblib` was not produced.
