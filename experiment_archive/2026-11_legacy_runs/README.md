# NOVEL-IDS legacy experiment run archive (November 2026)

This folder preserves a curated subset of historical run artifacts for collaborators.
It is intentionally separate from the active source tree and contains no source-code
improvements or edits to the novel-ids-project branch.

## Contents
- stage5/: Stage 5 lambda-selection metadata and console evidence for the recorded
  lambda sweep. Checkpoint binaries and backup copies are intentionally excluded.
- stage6/accepted_candidate09_lambda1_seed42/: accepted Stage 6 candidate metadata,
  freeze manifest, and fast-path summary (not model weights).
- stage6/parallel_preparation_20261124/: Stage 6 screening, reproducibility, and
  Stage 7 handoff notes.
- stage6/phase2_fastpath_20261125/: experiment configuration, selection, and
  comparison/result summaries from the Stage 6 fast-path work.
- stage7_11/: lambda=0.05 three-seed run configs, result summaries, validation
  histories, selection and comparison records.

## Reproduction requirements
1. Clone this repository and use the source files and scripts already present in the
   repository's src/, config/, and scripts/ directories.
2. Obtain the exact datasets independently from their authorized sources; raw datasets
   are not stored here.
3. Follow the corresponding run configuration and reproducibility notes before
   launching an experiment. Confirm the source revision, dataset hashes, split
   manifests, preprocessing policy, and random seeds before comparing results.
4. Treat archived metrics as historical evidence, not a guarantee of identical results
   on a different software/hardware environment.

## Deliberate exclusions
No raw datasets, generated feature caches, .npy/.npz arrays, .pt/.pth checkpoints,
temporary retry logs, or unrelated later development/improvement files are included.
The archive does not replace the Stage 5/6/7 source code or the required datasets.

SHA256_MANIFEST.csv records the exact archived files and their hashes.
