# CIC-IDS2017 Task 3/4 available-run comparison

- Same development rows: 93,407 (verified by sample_index)
- Shared-family rows scored: 80,743
- Sample: seed 42, cap 15,000 per raw label, singleton feature groups only.

| Run | Shared macro-F1 | Accuracy | Accepted coverage | Unfamiliar rate |
|---|---:|---:|---:|---:|
| primary_full_seed43 | 0.136131 | 0.139418 | 0.00% | 100.00% |
| shared_only_seed42 | 0.323209 | 0.458950 | 0.00% | 100.00% |
| shared_only_seed43 | 0.343917 | 0.463025 | 0.00% | 100.00% |
| fixed_gate1_seed42 | 0.323873 | 0.299320 | 0.00% | 100.00% |
| fixed_gate1_seed43 | 0.494605 | 0.552048 | 0.00% | 100.00% |
| adaptive_gate_seed42 | 0.082100 | 0.059683 | 0.00% | 100.00% |
| adaptive_gate_seed43 | 0.166344 | 0.165154 | 0.00% | 100.00% |

## Paired two-seed deltas

| Seed | Fixed gate 1 − shared only | Adaptive gate − shared only | Adaptive gate − fixed gate 1 |
|---|---:|---:|---:|
| seed42 | +0.000663 | -0.241110 | -0.241773 |
| seed43 | +0.150688 | -0.177573 | -0.328261 |

## Per-class metrics

### primary_full_seed43
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.1194 | 0.1206 | 0.1200 |
| DoS | 50,743 | 0.9841 | 0.0159 | 0.0313 |
| Probe_Recon | 15,000 | 0.1655 | 0.5761 | 0.2571 |

### shared_only_seed42
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.3417 | 0.3301 | 0.3358 |
| DoS | 50,743 | 0.6341 | 0.6326 | 0.6333 |
| Probe_Recon | 15,000 | 0.0006 | 0.0005 | 0.0005 |

### shared_only_seed43
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.4535 | 0.3478 | 0.3937 |
| DoS | 50,743 | 0.6391 | 0.6335 | 0.6363 |
| Probe_Recon | 15,000 | 0.0019 | 0.0017 | 0.0018 |

### fixed_gate1_seed42
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.4059 | 0.4831 | 0.4411 |
| DoS | 50,743 | 0.8062 | 0.1717 | 0.2831 |
| Probe_Recon | 15,000 | 0.1598 | 0.5474 | 0.2474 |

### fixed_gate1_seed43
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.2543 | 0.5717 | 0.3520 |
| DoS | 50,743 | 0.8843 | 0.6028 | 0.7169 |
| Probe_Recon | 15,000 | 0.4884 | 0.3607 | 0.4150 |

### adaptive_gate_seed42
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.1256 | 0.1283 | 0.1269 |
| DoS | 50,743 | 0.8151 | 0.0207 | 0.0403 |
| Probe_Recon | 15,000 | 0.0582 | 0.1231 | 0.0790 |

### adaptive_gate_seed43
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.1479 | 0.1729 | 0.1594 |
| DoS | 50,743 | 0.9444 | 0.0013 | 0.0027 |
| Probe_Recon | 15,000 | 0.2207 | 0.7115 | 0.3369 |

## Important limits

These are two-seed target evaluations of the available trained ablations, not the required five-seed Task 4. The available variants distinguish fixed gate 1 and adaptive gate; they do not complete the explicit direct-concatenation, fixed-random-projection versus learned-residual, or decorrelation-loss off/on pairs. All rows are rejected as Unfamiliar by the frozen decision layer, so these are before-rejection diagnostic scores only.

Per-row row IDs, true families, predicted families, decisions, confidence, OOD scores, and class probabilities for every run are saved in cic_ids2017_all_variant_predictions.csv.
