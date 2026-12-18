#!/usr/bin/env bash
# Re-run a finished run's test evaluation with recording on, for videos (scripts/render_rollouts.py).
# Writes $P3_DATA/rollouts/<run>/clips/<clip>.npz for every test clip and the evaluation metrics to
# $P3_DATA/rollouts/<run>/loco_test; with the same seed as run_transfer.sh they should equal the
# run's test result in results/eval_<robot>.csv.
#   bash scripts/record_rollouts.sh <exp config> <run> <motion lib dir> [checkpoint step]
# The checkpoint defaults to the last one of the run's latest run folder.
set -euo pipefail
exp=$1; run=$2; ml=$(realpath "$3"); step=${4:-}
source /local_data/mw5945/project3/install/env.sh >/dev/null
rundir=$(ls -td "$P3_DATA"/runs/*/manager/universal_token/all_modes/"${exp}_${run}"-*/ | head -1)
if [ -n "$step" ]; then
  ck=$(printf "%smodel_step_%06d.pt" "$rundir" "$step")
else
  ck=$(ls "$rundir"model_step_*.pt | sort | tail -1)
fi
out=$P3_DATA/rollouts/$run
mkdir -p "$out"
echo "[p3] $(date '+%F %T') record $run: $ck (gpu=$CUDA_VISIBLE_DEVICES)"
bash "$P3/scripts/eval.sh" "$ck" "$ml/loco_test" "$out/loco_test" ++seed=0 +p3_record_dir="$out/clips" \
  > "$out/record.log" 2>&1 || { echo "[p3] $run: evaluation failed, see $out/record.log"; exit 1; }
grep -a "\[p3\] record" "$out/loco_test/eval.log" | tail -2
