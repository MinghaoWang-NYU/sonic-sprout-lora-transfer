# Results

Tracking evaluation with SONIC's `im_eval` callback, G1 encoder (`scripts/eval.sh`), summarised by
`scripts/summarize_eval.py`. Columns: success and progress in %, MPJPE global / root-relative /
Procrustes-aligned in mm, velocity and acceleration errors, feet-only global MPJPE (mm).

- `eval_g1.csv`: released checkpoint on G1 (`g1_release`); the same weights wrapped in the
  adapter with the identity map, untrained (`g1_identity_adapter`), with the current repo's
  mass randomisation (wrists/torso x0.8-2.5) and with the release's (x0.8-1.5, `_mass15`).
- `eval_h2.csv`: transfer to Unitree H2 with SONIC's shipped H2 files; `<run>_s<step>` = checkpoint
  after <step> iterations (`h2_b0_s0` = zero-shot adapter).
- `eval_h2p3.csv`: the same transfer with H2 rebuilt from its URDF by our own scripts (robot type
  `h2p3`, the path Sprout takes).
- `eval_sprout.csv`: transfer to Fauna Sprout (model from fauna-lab via `scripts/get_sprout.sh`, set up
  with `scripts/setup_robot.sh sprout ...`); same run naming.
- `curves/`: per-iteration training statistics from `scripts/parse_train_log.py`; mean episode
  length and return are SONIC's, over the last 100 finished episodes.
- `figures/`: `<robot>_training` (episode length and return, trailing median over 25 iterations)
  and `<robot>_checkpoints` (validation success and MPJPE-L per checkpoint), from
  `scripts/plot_results.py`.
- `failure_analysis.json`: per-clip outcomes of every run's test clips, failure rates by motion
  class, tilt and root height at failure, per-joint errors and root drift over time
  (`scripts/failure_analysis.py`; figures in `report/figures/`).

`bash scripts/collect_results.sh <robot>` rebuilds the curves, the robot's evaluation table and its
figures from all runs so far.
