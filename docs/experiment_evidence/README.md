# NOVEL-IDS experiment evidence package

This directory is the curated, version-controlled record of the important experiment reports and compact evidence artifacts. It is not a copy of the full `C:\NOVEL_IDS_runs` archive.

## Task status against the supplied experiment plan

| Task | Status in this package | Main evidence / interpretation |
|---|---|---|
| 1 — Saved-results metric audit | Verified for the archived primary-model predictions, with evidence boundaries | `task1/TASK1_METRIC_AUDIT.md`. The NSL-KDD 78.4872% figure is the HGB baseline, while 78.9671% is the primary NOVEL-IDS result. Original source test sets were kept closed during the audit. |
| 2 — Dataset preparation and labels | **Partial / not certified complete against the original ToN-IoT raw-capture criterion** | Inventory and mask report plus the 29 Dec archive recheck. The inspected ToN-IoT ZIP is structurally valid but has 0 actual PCAP/PCAPNG/CAP files and 0 exact `conn.log` files; placeholders and an embedded download-error list show missing raw members. IoT-23v2 is a separate alternative diagnostic; it must not be represented as the original ToN-IoT blind test. |
| 3 — Comparison models | Baseline matrix completed; full task acceptance remains bounded by the specific comparison requirements | Three-seed HGB/common-feature MLP/all-78 MLP summary and same-row comparator audit. CIC-IDS2017 values are development diagnostics, not independent-test metrics. |
| 4 — Learned residual ablations | **Partial** | The archived comparison contains two-seed gate ablations only. The five-seed paired matrix and other required controlled contrasts are not certified complete by the included evidence. |
| 5 — Selective alignment | Complete for the reported three-seed validation matrix | Alignment-off, ordinary CORAL and compatibility-weighted CORAL; source-identity probe remains 100% in the reported setting. Results are descriptive validation comparisons, not a statistical-significance claim. |
| 6 — Missed attacks / loss comparison | Complete for the reported development/validation experiments | Controlled class-weighted CE versus focal-loss comparison and per-class diagnostics. No independent external test was used for this comparison. |
| 7 — Unknown-traffic rejection | Complete for the reported processed-family experiment; scope-limited | Withheld processed injection family and OOD score comparison. Raw capture identity/provenance is not established by these processed records. Zero-coverage outcomes are retained. |
| 8 — Runtime and memory | Complete for the reported benchmark scope | Five-run CPU benchmark on the same 5,000-row CIC-IDS2017 development input. This is not a GPU or production deployment benchmark. |
| 9 — Final external test | **Partial** | IoT-23v2 alternative diagnostic and same-researcher rebuild evidence are retained. The original ToN-IoT blind capture test, paired-difference confidence interval, and independent-student rebuild remain unmet. Formal approval of IoT-23v2 as a scope replacement is not assumed here. |

## Additional experiments and later evaluation

- `supplementary/` contains the Phase 3 frozen HGB selection manifest and Phase 4 feature-shift, subtype-holdout, and auxiliary-subtype experiment evidence. The auxiliary subtype objective was not adopted into production because its full-data results did not improve the family-only baseline and its held-out gains were variable.
- `phase9/` contains the 29 Dec validation/test evaluation reports and metrics. These are reported with the documented validation/test exposure caveat: the G1 candidate was developed after the primary test predictions had been opened, so the result is not an untouched blind-holdout estimate.
- No result in this package establishes 90% overall accuracy or 90% cross-dataset generalization.

## Reproducibility scripts

`../scripts/experiment_evidence/` contains the selected experiment and audit scripts corresponding to reports in this package. They require the project source tree, the appropriate approved input data, and their run-specific configuration. This repository package intentionally does not include private datasets or local run directories.

## Deliberately excluded from GitHub

Raw datasets, PCAPs, Zeek logs, processed source datasets, full row-level prediction exports, large `.npy` arrays, model checkpoints/weights, `.venv`, temporary logs, and the complete run folders remain in local experiment storage. The compact reports, small metrics/manifests, and selected scripts are the shareable record; use the SHA256 manifest in this folder to verify these committed files.
