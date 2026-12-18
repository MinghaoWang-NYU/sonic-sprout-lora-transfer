# Results

Tracking evaluation with SONIC's `im_eval` callback, G1 encoder (`scripts/eval.sh`), summarised by
`scripts/summarize_eval.py`. Columns: success and progress in %, MPJPE global / root-relative /
Procrustes-aligned in mm, velocity and acceleration errors, feet-only global MPJPE (mm).

- `eval_g1.csv`: released checkpoint on G1 (`g1_release`); the same weights wrapped in the
  adapter with the identity map, untrained (`g1_identity_adapter`), with the current repo's
  mass randomisation (wrists/torso x0.8-2.5) and with the release's (x0.8-1.5, `_mass15`).
- `eval_h2.csv`: transfer to Unitree H2; `<run>_s<step>` = checkpoint after <step> iterations
  (`h2_b0_s0` = zero-shot adapter).
- `curves/`: per-iteration training statistics from `scripts/parse_train_log.py`.
