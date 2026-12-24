# NOVEL-IDS Stage 6 screening — reproducibility record

## Run identity

- Run directory: `C:\NOVEL_IDS_runs\stage6\approved_screening_20261124_trainvalfix01`
- Separate preparation directory: `C:\NOVEL_IDS_runs\stage6\parallel_preparation_20261124`
- Screening seed: 42
- Finalist seeds if eligible: 42, 43, 44
- Candidate matrix: 9 configurations (64D trainable projection × 3 lambda_red; 64D fixed semi-orthogonal × 3; 128D identity × 3).
- Lambda_red candidates: 0.01, 0.1, 1.0
- Training cap: 10,000 steps; validation every 500; batch 256 per source dataset; variance floor 1e-4.

## Frozen Stage 5 input

- Snapshot: `C:\NOVEL_IDS_runs\stage6\stage5_input_snapshot\best.pt`
- SHA-256: `9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712e406dcf02b`
- Checkpoint metadata: seed 42, Phase A, lambda 0.1, step 8,000.
- Stage 5 snapshot and protected files are read-only inputs.

## Protected Stage 5 file hashes

| File | SHA-256 |
|---|---|
| `src/novel_ids/representation/stage5_training.py` | `ee3d8fe2da5c76f9fbac1d75e48eaa029e6a13af68f96cf3bc81f13d22f98267` |
| `src/novel_ids/representation/stage5_training_candidate.py` | `0a1c75a046c9ce86bf122d4e4cecb65df14365e2114760040b30d52787015130` |
| `src/novel_ids/representation/dual_encoder.py` | `1ff74d97e651c541b9ab6f84ec762f054d6cf03e24f054a8bdf9c8d723ac0ffc` |
| `src/novel_ids/representation/classification_head.py` | `d4d0c337ac8c9a234239461282dfd5a4753b7a660c9ada91d9c404b77900eed8` |
| `src/novel_ids/representation/reconstruction_decoder.py` | `e043aec1f54367a18a89da762fe2bfd24a1898aa5fea07aa2b81ab85f865243a` |
| `src/novel_ids/representation/feature_identity.py` | `d82c46aacca3c4c53777a8ab7c2f1d0930fe8e44e2d554a912578482091942ac` |
| `config/datasets.yaml` | `ade3cb9e5e12015542eceb6bb2acfa5f440551f72278ade7c5bf4a955fe836be` |
| `config/preprocessing_policy.yaml` | `123bdd2104d01c0839e93aaf7b2322072786af7987aa7213a2247878cbccd6ef` |

## Data isolation

- Training/validation source datasets: NSL-KDD and UNSW-NB15.
- Training input artifacts are feature/mask-only; labels are held in separate label artifacts for probes.
- Train/validation row counts: NSL-KDD 100,778 / 25,074; UNSW-NB15 140,273 / 32,999.
- Test and unseen partitions are excluded from Stage 6 training and model selection.
- The corrected anti-leakage loader path uses `data/interim/stage6_trainval_only/` and rejects test partitions/unexpected artifact fields.

## Runtime recorded in checkpoints

- Python 3.13.2
- PyTorch 2.11.0+cu128
- NumPy 2.5.5
- Device recorded: CUDA

## Exact configuration

`experiment_config.json` is copied from the active run without modification to this preparation folder. It is the machine-readable record for the candidate matrix and training settings.

## Boundaries

No test/unseen evaluation, Stage 7+ training, joint fine-tuning, package installation, Git operation, or changes to Stage 5 source/checkpoint/config/data are part of this screening.
