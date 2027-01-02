# Original encoder checkpoint manifest

These two compact model weights are included because Task 4 explicitly requires the original encoders. They are not temporary experiment outputs.

| File | Purpose | Size | SHA-256 |
|---|---|---:|---|
| `assets/checkpoints/original_encoders/stage5_best.pt` | Original frozen Stage 5 snapshot | 7,531,673 bytes | `9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712e406dcf02b` |
| `assets/checkpoints/original_encoders/stage6_candidate09_lambda1_seed42_best.pt` | Accepted Stage 6 candidate09, lambda=1.0, seed=42 | 15,337,553 bytes | `1c66f6f8d1a029266e5a637b5db4d6f49881988bf16462d2c3fbc09cd704ecbd` |

The Stage 6 checkpoint records the exact Stage 5 checkpoint hash in its provenance. The Task 7 runner verifies both checkpoint hashes and the protected Stage 5 source-code hashes before execution.

The original Task 7 runner and Stage 5 cache builder now default to these repository assets. Task 3 uses newly trained checkpoints supplied explicitly on the command line. Do not overwrite these original assets with Task 3 checkpoints.

The checkpoints add approximately 22 MB to the repository archive. This is intentional: they are the exact model artifacts required to reproduce the original-encoder Task 4 runs. Raw datasets, processed row-level artifacts, prediction arrays, caches, and the full runs folder remain excluded.
