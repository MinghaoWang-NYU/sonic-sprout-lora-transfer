#!/usr/bin/env bash
# Tracking evaluation with SONIC's im_eval callback, G1 encoder only (the official command from
# gear_sonic/eval_exp.py), one motion set per call.
#   bash scripts/eval.sh <checkpoint.pt> <motion dir> <output dir> [extra Hydra overrides ...]
# Writes <output dir>/metrics_eval.json and eval.log. NUM_ENVS (default 256) sets the batch size.
set -euo pipefail
source /local_data/mw5945/project3/install/env.sh
ckpt=$1; motions=$2; out=$3; shift 3
mkdir -p "$out"
echo "[p3] $(date '+%F %T') eval ckpt=$ckpt motions=$motions gpu=$CUDA_VISIBLE_DEVICES"
python gear_sonic/eval_agent_trl.py +checkpoint="$ckpt" +headless=True \
  ++eval_callbacks=im_eval ++run_eval_loop=False ++num_envs="${NUM_ENVS:-256}" \
  ++eval_output_dir="$out" ++use_encoder=g1 \
  ++manager_env.commands.motion.motion_lib_cfg.multi_thread=False \
  ++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=dummy \
  +manager_env/terminations=tracking/eval \
  ++manager_env.commands.motion.motion_lib_cfg.motion_file="$motions" \
  +log_keys="$(basename "$motions")_g1" "$@" 2>&1 | tee "$out/eval.log"
