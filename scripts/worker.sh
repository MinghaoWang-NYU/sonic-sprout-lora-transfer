#!/usr/bin/env bash
# GPU worker: runs queued transfer jobs (scripts/run_transfer.sh) one at a time on this GPU.
#   CUDA_VISIBLE_DEVICES=<gpu> bash scripts/worker.sh <queue file> [tmux session to wait for]
# Queue lines: <run name> <exp config> <motion lib dir> <iters> [Hydra overrides ...]; '#' starts a
# comment. A worker claims a job by creating $P3_DATA/jobs/<run name>.claimed (mkdir is atomic), so
# several workers (one per GPU) can share a queue. The file is re-read after every job: add, drop or
# reorder lines at any time; delete a .claimed folder to run that job again.
set -uo pipefail
queue=$(realpath "$1"); wait_for=${2:-}
source /local_data/mw5945/project3/install/env.sh >/dev/null
if [ -n "$wait_for" ]; then
  while tmux has-session -t "$wait_for" 2>/dev/null; do sleep 60; done
fi
mkdir -p "$P3_DATA/jobs"
while true; do
  job=""
  while read -r name exp ml iters rest; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    if mkdir "$P3_DATA/jobs/$name.claimed" 2>/dev/null; then job=$name; break; fi
  done < "$queue"
  if [ -z "$job" ]; then echo "[worker] $(date '+%F %T') queue empty, stopping"; break; fi
  echo "gpu=$CUDA_VISIBLE_DEVICES start=$(date '+%F %T')" > "$P3_DATA/jobs/$job.claimed/info"
  echo "[worker] $(date '+%F %T') $job on GPU $CUDA_VISIBLE_DEVICES: $exp $iters $rest"
  # eval keeps quoted overrides (lists, dicts) intact and expands $P3_DATA in the motion path
  eval "bash \"$P3/scripts/run_transfer.sh\" $exp $job $ml $iters $rest"
  echo "end=$(date '+%F %T')" >> "$P3_DATA/jobs/$job.claimed/info"
  echo "[worker] $(date '+%F %T') $job finished"
done
