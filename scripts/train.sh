#!/usr/bin/env bash
# Launch a Project 3 training run on Maxwell (inside tmux).
#   bash scripts/train.sh <exp config> <run name> [extra Hydra overrides ...]
# e.g. bash scripts/train.sh sonic_p3_g1probe probe num_envs=64 ++algo.config.num_learning_iterations=5 \
#        ++manager_env.commands.motion.motion_lib_cfg.motion_file=sample_data/robot_filtered
set -euo pipefail
source /local_data/mw5945/project3/install/env.sh
exp=$1; run=$2; shift 2
mkdir -p "$P3_DATA/runs" "$P3/logs"
echo "[p3] $(date '+%F %T') exp=$exp run=$run gpu=$CUDA_VISIBLE_DEVICES"
python gear_sonic/train_agent_trl.py +exp=manager/universal_token/all_modes/$exp \
  "~manager_env.commands.motion.encoder_sample_probs.teleop" \
  "~manager_env.commands.motion.encoder_sample_probs.smpl" \
  headless=True use_wandb=false base_dir="$P3_DATA/runs" exp_var="$run" "$@" \
  2>&1 | tee "$P3/logs/train_${exp}_${run}.log"
