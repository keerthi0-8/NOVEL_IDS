# NOVEL-IDS — Completed Work Documentation

**Project:** NOVEL-IDS: Uncertainty-Aware Heterogeneous Feature Integration with Residual-Preserving Cross-Domain Intrusion Detection  
**Documentation purpose:** Record the implemented components, verified engineering work, and saved experimental results that are available in the project repository.  
**Primary references:** `NOVEL_IDS_MASTER_SPEC.md`, `docs/APPROVALS_2026-11-26.md`, `docs/STAGES_6_TO_12_SPEC.md`, `docs/STATUS_VERIFIED.md`, `docs/FINAL_HANDOVER.md`, `docs/EVALUATION_REPORT.md`, and `docs/INFERENCE_API.md`.

---

## 1. Project objective

NOVEL-IDS is designed to detect normal and malicious network traffic across heterogeneous intrusion-detection datasets. It addresses differences in feature spaces and traffic distributions by retaining dataset-specific information while learning a common representation for classification.

The implemented workflow uses NSL-KDD and UNSW-NB15 as source datasets. It includes dataset profiling and onboarding, feature harmonization, dataset-aware preprocessing, shared and dataset-specific representation learning, residual extraction, adaptive fusion, selective alignment, Transformer-based classification, and uncertainty/OOD-aware final decisions.

The system exposes four final decision types:

- **Normal**
- **Known attack** — with a predicted category
- **Uncertain**
- **Unfamiliar**

The original dataset labels and dataset-specific attack categories are retained according to the configured taxonomy.

## 2. Dataset profiling and preprocessing

### 2.1 Source datasets

The project includes source-data processing workflows for:

- NSL-KDD
- UNSW-NB15

The source schemas contain 41 NSL-KDD input features and 42 UNSW-NB15 input features. The unified feature representation uses 78 feature identities: five shared feature identities, 36 NSL-KDD-specific identities, and 37 UNSW-NB15-specific identities.

### 2.2 Feature harmonization

The semantic feature registry records feature identity and correspondence information. Five shared feature concepts are used in the source mapping:

1. Flow duration
2. Transport protocol
3. Network service
4. Source-to-destination bytes
5. Destination-to-source bytes

Feature matching and compatibility information are retained separately from the original source columns. Dataset-specific features are preserved rather than discarded to force a common input schema.

### 2.3 Preprocessing and unified representation

The preprocessing pipeline supports:

- Dataset-aware numeric preprocessing and scaling.
- Dataset-specific categorical vocabularies and embeddings.
- Explicit handling of unknown categorical values.
- Feature identity representations.
- Availability and missingness masks.
- Separate representations for numeric and categorical inputs.
- Preservation of structurally unavailable features through masks and learnable representations.

The model input is represented using values, feature identities, and availability/missingness information. The processed artifacts include numeric values, categorical values, availability masks, missingness masks, token masks, and labels.

## 3. Representation learning and residual information

### Stage 5 — Shared encoder and dataset adapters

The Stage 5 representation pipeline contains two branches:

- **Shared encoder:** extracts a common representation from the unified input.
- **Dataset-specific adapter:** retains dataset-conditioned information.

The shared and dataset-specific representations are 128-dimensional. The Stage 5 model and its approved artifacts are treated as frozen inputs to the later stages.

### Stage 6 — Residual information learning

Stage 6 extracts dataset-specific residual information not represented by the shared branch. The residual pathway uses a predictor, residual encoder, and training-time reconstruction objective. The selected downstream residual representation is projected to 128 dimensions.

The approved Stage 6 configuration is Candidate 09 with `lambda_decorr = 1.0`. The project records the following qualification for this result:

> Stage 6 accepted with qualifications: the residual carries measurable detection information beyond random features; the learned encoder does not exceed a random projection of E_d; the original rank gate fails; the effect of L_decorr is not distinguishable from noise on a single seed.

The Stage 5 and Stage 6 components remain frozen during the approved later-stage training policy.

## 4. Adaptive fusion, alignment, and unified representation

### Stage 7 — Adaptive residual fusion

The adaptive gate controls how much residual information is added to the shared representation:

`G = sigmoid(W_g[Z_s; R_proj] + b_g)`

The fused representation is:

`Z_f = Z_s + G ⊙ R_proj`

The gate is dimension-wise and uses a conservative negative bias initialization. Gate statistics are available for inspection.

### Stage 8 — Compatibility-aware selective alignment

Stage 8 estimates sample-level compatibility using onboarding feature-match confidence and cross-domain representation distance. The compatibility value is a scalar per sample, bounded between 0.05 and 0.95, and is detached from gradient updates.

The alignment branch constructs:

- `A = W_a Z_f` — aligned representation
- `U = W_u Z_d` — dataset-specific representation

A compatibility-weighted normalized CORAL objective is used for alignment. The approved selected coefficient is `lambda_coral = 0.05`. Source-training reference statistics are frozen for inference.

### Stage 9 — Unified representation

The unified representation combines shared, residual, aligned, and dataset-specific information:

`Z_u = Z_s + G ⊙ R_proj + C ⊙ A + (1-C) ⊙ U`

The resulting unified representation has 128 dimensions. Intermediate representations and compatibility/gate values are retained for diagnostics.

## 5. Transformer and classification

### Stage 10 — Transformer encoder

Feature tokens are conditioned using the unified representation. The approved Transformer configuration is:

- Two Transformer encoder layers.
- Four attention heads.
- Hidden dimension 128.
- Feed-forward dimension 256.
- Dropout 0.1.
- GELU activation and LayerNorm.
- Availability-based key-padding mask.
- CLS representation initialized from the unified representation.

The availability mask prevents structurally unavailable feature tokens from contributing to the attention computation.

### Stage 11 — Classification, calibration, and OOD scoring

The classifier uses the configured unified taxonomy and class-weighted cross-entropy. Class weights are derived from training labels. Temperature calibration and OOD thresholds are fitted using source validation data.

The implemented OOD components include:

- Calibrated maximum-softmax probability for confidence-based uncertainty.
- Energy score from classifier logits.
- Class-conditional Mahalanobis distance on the Transformer representation.
- A combined OOD score formed by averaging source-training z-scored Mahalanobis and energy scores.

The confidence and OOD thresholds are validation-derived.

### Stage 12 — Final decision policy

The decision policy applies the following precedence:

1. If the combined OOD score exceeds the OOD threshold, return **Unfamiliar**.
2. Otherwise, if calibrated maximum-class probability is below the confidence threshold, return **Uncertain**.
3. Otherwise, return **Normal** or **Known attack**, including the predicted category and confidence.

The decision policy does not emit attack categories outside the configured taxonomy.

## 6. Training and experimental artifacts

The repository contains training scripts, saved configurations, validation histories, checkpoint references, and experimental records for the representation and later-stage model components.

The saved Stage 7–11 experiment records include multi-seed CORAL screening runs for seeds 42–44 and multiple alignment coefficients. A completed pooled class-weighted training record is also available:

- Seed: 43
- Batch size: 256
- Learning rate: 0.0005
- Training steps recorded: 8,000
- Selected validation checkpoint: step 5,000
- NSL-KDD validation macro-F1: 0.934739
- UNSW-NB15 validation macro-F1: 0.563617
- Mean of the two dataset validation macro-F1 values: 0.749178

These values are validation results from the saved class-weighted run.

## 7. Source-dataset evaluation results

The repository contains saved one-shot source evaluation predictions, confusion matrices, per-class metrics, and evaluation reports. The independent evaluation views are summarized below.

### 7.1 NSL-KDD independent evaluation

- Rows evaluated: 21,880
- Accuracy: 78.9671%
- Macro-F1: 62.7273%
- Weighted-F1: 76.5124%
- Macro ROC-AUC (one-vs-rest): 0.945973
- Macro PR-AUC (one-vs-rest): 0.728371

### 7.2 UNSW-NB15 independent evaluation

- Rows evaluated: 73,791
- Accuracy: 76.1692%
- Macro-F1: 46.0816%
- Weighted-F1: 78.6651%
- Macro ROC-AUC (one-vs-rest): 0.964292
- Macro PR-AUC (one-vs-rest): 0.507606

The project also stores full-split evaluation results, per-class precision/recall/F1/support, confusion matrices, normalized confusion matrices, decision counts, and confidence-ranked coverage summaries. Results are reported separately by dataset because their label spaces and class distributions differ.

## 8. Missed-prediction analysis for UNSW-NB15

The saved independent UNSW-NB15 confusion results were reviewed for the two specified classes.

### 8.1 UNSW_Analysis

- Support: 552
- Correct predictions: 0
- Recall: 0.00%
- Main misclassifications: 463 as DoS, 44 as UNSW_Exploits, and 42 as Normal.

### 8.2 UNSW_Backdoor

- Support: 579
- Correct predictions: 23
- Recall: 3.97%
- Main misclassifications: 469 as DoS and 75 as UNSW_Exploits.

Both classes have training and validation support in the project records. The saved analysis therefore identifies substantial confusion with DoS and Exploits rather than absence of these labels from the training data.

## 9. OOD and confidence evidence

The implemented OOD policy combines energy and class-conditional Mahalanobis scores, while calibrated confidence contributes to the Uncertain decision.

The saved independent NSL-KDD test evaluation uses test-only attack rows as an OOD proxy:

- Rows: 21,880
- Combined OOD AUROC: 0.879961
- AUPR: 0.577862
- FPR at 95% TPR: 0.358382

The saved independent UNSW-NB15 partition has no positive OOD-proxy examples, so OOD AUROC/AUPR/FPR-at-95%-TPR are not defined for that partition.

Saved decision counts are also available:

- NSL-KDD: 10,965 Normal, 7,453 Known attack, and 3,462 Unfamiliar.
- UNSW-NB15: 25,971 Normal, 35,776 Known attack, 6,418 Uncertain, and 5,626 Unfamiliar.

Confidence-ranked coverage summaries are included in the evaluation report.

## 10. Backend inference API and onboarding

The project provides a public backend inference API and command-line interface for CSV onboarding and prediction. The API supports:

- Raw CSV input and chunked inference.
- Dataset profiling and feature matching.
- Recognized NSL-KDD and UNSW-NB15 source schemas.
- Generic onboarding for unknown schemas.
- Optional external feature metadata.
- Unlabeled target normalization modes for unseen schemas.
- Per-row decision, category, confidence, OOD score, and class probabilities.
- Dataset-level compatibility and trust information.
- Summary JSON output.
- Configurable batch and chunk sizes.
- CPU inference, with optional CUDA support.

For exact recognized source schemas, the API reuses the stored training-fitted source preprocessor. The recognized NSL-KDD route matched 41/41 features and the UNSW-NB15 route matched 42/42 features, each with compatibility 1.0 and High trust.

The saved 500-row raw-source validation parity checks report maximum probability differences of 2.47e-7 for NSL-KDD and 5.73e-7 for UNSW-NB15 against the saved validation probabilities, within the documented 1e-5 tolerance.

A 12-row raw NSL-KDD validation example is included under `docs/examples/`. It contains raw feature columns without labels and demonstrates source-schema recognition and inference.

## 11. Streamlit inference dashboard

The root `app.py` provides an inference-only Streamlit frontend connected to the backend API.

The dashboard includes:

- Dashboard overview and session metrics.
- Traffic Analysis page for CSV/XLSX upload and schema selection.
- Analysis Results page with Stage 12 decision counts, confidence, attack-probability display, category charts, optional evaluation, confusion matrix, searchable result table, and exports.
- Prediction History for session-local prior analyses.

The UI loads the frozen model through the backend loader and does not perform training or fine-tuning. It supports Normal, Known attack, Uncertain, and Unfamiliar decisions. CSV and JSON summary exports are wired through the results interface.

The dashboard documentation records successful syntax compilation, Streamlit AppTest rendering checks, CSV/XLSX conversion smoke tests, and HTTP health checks.

## 12. Verification and reproducibility artifacts

The repository includes focused automated tests and verification records for the model stages, onboarding, inference, and decision policy.

Recent focused checks recorded during implementation include:

- Dual-encoder test module: 19 passed.
- Focused Stage 7–12 test group: 44 passed.
- Stage 11/12 CPU smoke checks for finite energy scores and expected decision outputs.
- Source-schema recognition and raw-input parity checks.
- API tests for label exclusion, unknown schemas, malformed values, NaN/Inf handling, streaming, and decision precedence.
- Dashboard rendering and endpoint checks.

The project also contains:

- `PROGRESS.md` — chronological implementation and experiment record.
- `docs/DECISION_RECORD.md` — approved technical decisions.
- `docs/APPROVALS_2026-11-26.md` — user-approved implementation and experiment configuration.
- `docs/EVALUATION_REPORT.md` and related saved metric files.
- `docs/INFERENCE_API.md` — backend API usage and output schema.
- `docs/DASHBOARD.md` — frontend setup and operation.
- `docs/FINAL_HANDOVER.md` — project handover summary.
- `config/` — dataset, preprocessing, taxonomy, and inference configurations.
- `tests/` — automated implementation and contract tests.

## 13. Main equations

For convenient reference, the principal representation equations are:

**Adaptive residual gate**

`G = sigmoid(W_g[Z_s;R_proj] + b_g)`

**Residual fusion**

`Z_f = Z_s + G ⊙ R_proj`

**Compatibility-aware branches**

`A = W_a Z_f`

`U = W_u Z_d`

**Unified representation**

`Z_u = Z_s + G ⊙ R_proj + C ⊙ A + (1-C) ⊙ U`

These equations describe the implemented fusion and alignment pathway from the shared and dataset-specific representations to the Transformer input.

## 14. Repository navigation

| Location | Purpose |
|---|---|
| `src/novel_ids/` | Core model, representation, onboarding, preprocessing, and inference implementation |
| `config/` | Dataset, preprocessing, taxonomy, and inference configuration |
| `scripts/` | Training, evaluation, validation, and utility scripts |
| `tests/` | Automated tests |
| `data/` | Project data and processed artifacts, where present |
| `demo_samples/` | Demo input samples and usage notes |
| `docs/examples/` | Validation API example input/output and summaries |
| `docs/` | Specifications, reports, decisions, API and dashboard documentation |

---

**End of completed-work documentation.**
