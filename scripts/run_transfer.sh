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

# The evaluation script rebuilds the policy from the run folder's config.yaml, which already holds
# the training overrides (passing them again fails: base_eval has no p3 section). It always uses
# seed 0 (start-up randomisation of mass, friction, COM is seeded), whatever seed the run trained
# with, so every checkpoint meets the same evaluation conditions.
eval_args=("++seed=${EVAL_SEED:-0}")
evaluate() {  # <checkpoint> <split> <step>; a failed evaluation is logged with its first error line
  local out="$EV/${run}_s$3/$2"
  bash "$P3/scripts/eval.sh" "$1" "$ml/$2" "$out" "${eval_args[@]}" > /dev/null 2>&1
  [ -f "$out/metrics_eval.json" ] || echo "[p3] $(date '+%F %T') $run: evaluation of step $3 on $2 failed:" \
    "$(grep -a -m1 -E 'Error|Could not|Traceback|Exception' "$out/eval.log" 2>/dev/null)" | tee -a "$log"
}
steps=${EVAL_STEPS:-$(for s in 250 500 1000 1500 2000 3000 4000; do [ "$s" -le "$iters" ] && echo $s; done)}
[ "$iters" -eq 0 ] && steps=0
last=""
for s in $steps; do
  ck=$(printf "%s/model_step_%06d.pt" "$rundir" "$s")
  [ -f "$ck" ] || { echo "[p3] $run: missing $ck" | tee -a "$log"; continue; }
  evaluate "$ck" loco_val "$s"
  last=$ck; lasts=$s
done
[ -n "$last" ] && evaluate "$last" loco_test "$lasts"
files=()
for d in "$EV/${run}"_s*; do [[ "$(basename "$d")" =~ ^${run}_s[0-9]+$ ]] && files+=("$d"/*/metrics_eval.json); done
python "$P3/scripts/summarize_eval.py" "${files[@]}" | tee -a "$log"
echo "[p3] $(date '+%F %T') $run: done" | tee -a "$log"
