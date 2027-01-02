# Task 1 saved-result extraction

Source: `C:\NOVEL_IDS_runs\phaseC_recovery_20261126\results.json`

Source SHA-256: `640601c0395ce3fff0ca80be94a9b5a6cdf2d28f0284bfb0ab3615668e0a5601`

## NSL-KDD `test_only_attack_decisions`

Independent primary result:

```json
{
  "Unfamiliar": 2040,
  "Normal": 899,
  "Known_attack": 776
}
```

Full primary result:

```json
{
  "Unfamiliar": 2040,
  "Normal": 927,
  "Known_attack": 783
}
```

Exact JSON paths:
- `datasets.nsl_kdd.test_independent.primary.test_only_attack_decisions`
- `datasets.nsl_kdd.test_full.primary.test_only_attack_decisions`

## Stage 7 run inventory

The two archived Task 4 Stage 7 grid folders contain **35 result JSONs** in total. Their compact per-run summaries and source SHA-256 hashes are recorded in:
- `task1_saved_results_and_stage7_run_inventory.json`
- `task1_stage7_35_run_summary.csv`

This extraction reads existing saved files only. It does not rerun training, use validation for new tuning, or reopen the closed independent test partitions.
