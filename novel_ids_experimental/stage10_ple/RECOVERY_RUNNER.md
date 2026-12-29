# Stage 10 PLE recovery runner

- Original run_stage10_ple_experiment.py is preserved unchanged.
- Use run_stage10_ple_experiment_recovery.py for new full runs and future exact resumes.
- Complete recovery checkpoints include model/optimizer/scaler, Python/NumPy/Torch CPU+CUDA RNG, batch generator, per-dataset sampler RNG, permutations/cursors, validation history and early-stop state.
- Resume requires the same seed, PLE variant, CORAL coefficient, head mode, batch size, max steps and validation interval. Stage5/Stage6/taxonomy hashes are verified.
- Launch through C:\NOVEL_IDS_runs\launch_ple_detached.py so the child process is detached from the launcher console and stdout/stderr persist in the run-dir logs folder.
- Do not resume checkpoints from older runs that lack rng_python, rng_numpy, rng_torch, rng_cuda, rng_batch, rng_rows, permutations, and cursors. Start a fresh same-seed run instead.
