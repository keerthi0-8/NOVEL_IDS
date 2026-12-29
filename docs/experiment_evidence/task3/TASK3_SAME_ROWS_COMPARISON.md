# Task 3: CIC-IDS2017 same-row model comparison

- Development sample rows: 93,407
- Shared-family rows scored: 80,743
- Duplicate policy: singleton feature groups only; duplicated feature groups excluded from this sample.
- All models scored on the exact same sample_index / original_row_id rows.

| Model | Shared-family macro-F1 | Accuracy | Accepted coverage | Unfamiliar rate |
|---|---:|---:|---:|---:|
| primary_full | 0.136131 | 0.139418 | 0.00% | 100.00% |
| shared_only_transformer | 0.343917 | 0.463025 | 0.00% | 100.00% |

Full minus shared-only macro-F1: -0.207785.

## Per-family metrics

### primary_full
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.1194 | 0.1206 | 0.1200 |
| DoS | 50,743 | 0.9841 | 0.0159 | 0.0313 |
| Probe_Recon | 15,000 | 0.1655 | 0.5761 | 0.2571 |

### shared_only_transformer
| Family | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 15,000 | 0.4535 | 0.3478 | 0.3937 |
| DoS | 50,743 | 0.6391 | 0.6335 | 0.6363 |
| Probe_Recon | 15,000 | 0.0019 | 0.0017 | 0.0018 |

## Interpretation

Both models use the same frozen source-training data and the same CIC-IDS2017 development rows. The shared-only model is the available Stage 10 Transformer comparator with residual contribution and alignment disabled. These are single-seed results, not the required five-seed experiment. Decision coverage must be read separately from forced best-guess macro-F1.

Row-level IDs, true families, predicted families, decisions, confidence, OOD scores, and all class probabilities are saved in cic_ids2017_same_rows_predictions.csv.
