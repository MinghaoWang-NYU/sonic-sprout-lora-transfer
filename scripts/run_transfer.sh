#!/usr/bin/env bash
# One transfer run on a new robot: train on the training clips, then evaluate checkpoints on the
# validation clips and the last one on the test clips. ITERS=0 evaluates the untrained adapter
# (zero-shot, method B0).
#   bash scripts/run_transfer.sh <exp config> <run name> <motion lib dir> <iters> [Hydra overrides]
# e.g. bash scripts/run_transfer.sh sonic_p3_h2 h2_m1 $P3_DATA/motion_lib_h2 2000
#      bash scripts/run_transfer.sh sonic_p3_h2 h2_m3 $P3_DATA/motion_lib_h2 2000 p3.map_mode=learn_map_init
# Results: $P3_DATA/eval/<run name>_s<step>/{loco_val,loco_test}/metrics_eval.json; logs in
# $P3/logs/transfer_<run>.log (summary), train_<exp>_<run>.log and each eval dir's eval.log.
# Environment: EVAL_STEPS (default "250 500 1000 1500 2000 ..." up to iters), NUM_ENVS (4096).
# EVAL_ONLY=1 skips training and evaluates the run's latest run folder (after a crashed evaluation).
set -uo pipefail
exp=$1; run=$2; ml=$(realpath "$3"); iters=$4; shift 4
source /local_data/mw5945/project3/install/env.sh >/dev/null
EV=$P3_DATA/eval
log=$P3/logs/transfer_${run}.log
echo "[p3] $(date '+%F %T') $run: exp=$exp iters=$iters gpu=$CUDA_VISIBLE_DEVICES overrides: $*" | tee -a "$log"

if [ "${EVAL_ONLY:-0}" = 1 ]; then
  echo "[p3] $(date '+%F %T') $run: evaluation only (training already finished)" | tee -a "$log"
elif [ "$iters" -eq 0 ]; then
  bash "$P3/scripts/train.sh" "$exp" "$run" num_envs=16 +p3_save_init_only=true \
    ++manager_env.commands.motion.motion_lib_cfg.motion_file="$ml/loco_val" "$@" > /dev/null 2>&1
else
  bash "$P3/scripts/train.sh" "$exp" "$run" num_envs="${NUM_ENVS:-4096}" \
    ++algo.config.num_learning_iterations="$iters" \
    ++manager_env.commands.motion.motion_lib_cfg.motion_file="$ml/loco_train" "$@" > /dev/null 2>&1
fi
rundir=$(ls -td "$P3_DATA"/runs/*/manager/universal_token/all_modes/"${exp}_${run}"-*/ 2>/dev/null | head -1)
[ -n "$rundir" ] || { echo "[p3] $run: no run directory" | tee -a "$log"; exit 1; }
echo "[p3] $(date '+%F %T') $run: trained -> $rundir" | tee -a "$log"

# evaluation always uses seed 0 (start-up randomisation of mass, friction, COM is seeded), whatever
# seed the run trained with, so every checkpoint meets the same evaluation conditions
eval_args=()
for a in "$@"; do [[ "$a" == seed=* || "$a" == ++seed=* || "$a" == +seed=* ]] || eval_args+=("$a"); done
eval_args+=("++seed=${EVAL_SEED:-0}")
steps=${EVAL_STEPS:-$(for s in 250 500 1000 1500 2000 3000 4000; do [ "$s" -le "$iters" ] && echo $s; done)}
[ "$iters" -eq 0 ] && steps=0
last=""
for s in $steps; do
  ck=$(printf "%s/model_step_%06d.pt" "$rundir" "$s")
  [ -f "$ck" ] || { echo "[p3] $run: missing $ck" | tee -a "$log"; continue; }
  bash "$P3/scripts/eval.sh" "$ck" "$ml/loco_val" "$EV/${run}_s${s}/loco_val" "${eval_args[@]}" > /dev/null 2>&1
  last=$ck; lasts=$s
done
if [ -n "$last" ]; then
  bash "$P3/scripts/eval.sh" "$last" "$ml/loco_test" "$EV/${run}_s${lasts}/loco_test" "${eval_args[@]}" > /dev/null 2>&1
fi
python "$P3/scripts/summarize_eval.py" "$EV"/${run}_s*/*/metrics_eval.json | tee -a "$log"
echo "[p3] $(date '+%F %T') $run: done" | tee -a "$log"
