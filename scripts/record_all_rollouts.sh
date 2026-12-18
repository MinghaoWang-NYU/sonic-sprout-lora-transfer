#!/usr/bin/env bash
# Record the test clips of several finished runs one after another on one GPU
# (scripts/record_rollouts.sh), e.g. one tmux session per GPU.
#   CUDA_VISIBLE_DEVICES=1 bash scripts/record_all_rollouts.sh <exp>:<run>:<motion lib dir> ...
# Motion library paths must be absolute.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source /local_data/mw5945/project3/install/env.sh >/dev/null  # sets P3_DATA (and changes directory)
for spec in "$@"; do
  IFS=: read -r exp run ml <<< "$spec"
  if [ -f "$P3_DATA/rollouts/$run/loco_test/metrics_eval.json" ] && [ -n "$(ls "$P3_DATA/rollouts/$run/clips" 2>/dev/null)" ]; then
    echo "[p3] $run already recorded"; continue
  fi
  bash "$here/record_rollouts.sh" "$exp" "$run" "$ml"
done
