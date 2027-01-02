# Dataset and local artifact setup

The default config/datasets.yaml is part of the frozen Stage 5/6 checkpoint provenance and must remain byte-for-byte unchanged when running the frozen encoder pipeline. It retains the original local data paths. Portable, relative-path templates are provided for data preparation:

- config/datasets.bootstrap.yaml: original split and unified-artifact paths.
- config/datasets.v2.yaml: approved v2 no-test-overlap split and unified-artifact paths.
- config/datasets.frozen.yaml: exact frozen copy of the default datasets.yaml, for restoring after preparation.

The raw datasets and all row-level derived artifacts remain local and are not committed.

## 1. Place raw source datasets

Use this layout and the filenames below. The two portable config templates already reference these paths.

~~~text
data/
  raw/
    NSL-KDD/
      KDDTrain+.txt
      KDDTest+.txt
      Field Names.csv
    UNSW-NB15/
      UNSW_NB15_testing-set.csv
      UNSW_NB15_training-set.csv
      NUSW-NB15_features.csv
~~~

The UNSW filenames are intentionally mapped as follows: UNSW_NB15_testing-set.csv is the training source; UNSW_NB15_training-set.csv is the official test source. Do not swap them.

## 2. Build original split and unified artifacts

Temporarily activate the portable bootstrap configuration:

~~~powershell
Copy-Item config\datasets.bootstrap.yaml config\datasets.yaml -Force
python src\novel_ids\onboarding\create_validation_splits.py
python src\novel_ids\onboarding\build_unified_representation.py
~~~

This creates the original split and original unified artifacts used as the source for the v2 no-overlap derivation.

## 3. Build approved v2 no-overlap artifacts

~~~powershell
Copy-Item config\datasets.v2.yaml config\datasets.yaml -Force
python src\novel_ids\onboarding\create_nsl_kdd_validation_v2.py
python src\novel_ids\onboarding\create_unsw_validation_v2.py
python scripts\build_stage6_trainval_artifacts.py
~~~

The v2 builders derive new artifacts from the protected original split and unified artifacts, exclude source-test feature overlaps, and write row-alignment manifests. Do not manually alter the saved source-test partitions or use them for model/threshold selection.

## 4. Restore frozen configuration before Stage 5/6 or Task 7

~~~powershell
Copy-Item config\datasets.frozen.yaml config\datasets.yaml -Force
~~~

This restore is mandatory because the original encoder runner verifies the exact frozen configuration hash. The Task 3 preparation and training scripts preserve this file and use a runtime-only override to select filtered artifacts.

## 5. Verify feature metadata

~~~powershell
python scripts\experiment_evidence\restore_feature_metadata.py --check-only
~~~

To copy the included hash-verified metadata into an otherwise empty local processed-feature directory:

~~~powershell
python scripts\experiment_evidence\restore_feature_metadata.py
~~~

The restore script refuses to overwrite a local file whose hash differs unless --overwrite is explicitly supplied. Inspect any mismatch before overwriting.

## 6. Prepare Task 3/4 inputs

Task 3/4 runners require the generated v2 unified artifacts and the Stage 6 train/validation-only artifacts under data/interim/stage6_trainval_only/. Confirm the input/label row counts and the generated manifests before training. The official source-test partitions remain closed.
