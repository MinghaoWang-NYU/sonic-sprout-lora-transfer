#!/usr/bin/env bash
# GPU worker: runs queued transfer jobs (scripts/run_transfer.sh) one at a time on this GPU.
#   CUDA_VISIBLE_DEVICES=<gpu> bash scripts/worker.sh <queue file> [tmux session to wait for]
# Queue lines: <run name> <exp config> <motion lib dir> <iters> [Hydra overrides ...]; '#' starts a
# comment. A worker claims a job by creating $P3_DATA/jobs/<run name>.claimed (mkdir is atomic), so
# several workers (one per GPU) can share a queue. The file is re-read after every job: add, drop or
# reorder lines at any time; delete a .claimed folder to run that job again. A job starts only once
# its experiment config passed setup_robot.sh's smoke test ($P3_DATA/jobs/ready/<exp>) and its motion
# library exists. To stop a worker after its current job: touch $P3_DATA/jobs/stop_<worker id>, where the
# id is $WORKER_ID if set (e.g. gpu4b for a second worker on GPU 4), else gpu<CUDA_VISIBLE_DEVICES>.
set -uo pipefail
queue=$(realpath "$1"); wait_for=${2:-}
source /local_data/mw5945/project3/install/env.sh >/dev/null
if [ -n "$wait_for" ]; then
  while tmux has-session -t "$wait_for" 2>/dev/null; do sleep 60; done
fi
mkdir -p "$P3_DATA/jobs"
wid=${WORKER_ID:-gpu$CUDA_VISIBLE_DEVICES}
while true; do
  if [ -e "$P3_DATA/jobs/stop_$wid" ]; then
    echo "[worker] $(date '+%F %T') stop file found, stopping"; break
  fi
  job=""
  while read -r name exp ml iters rest; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [ -e "$P3_DATA/jobs/$name.claimed" ] && continue
    # not ready yet (data or config still being made): leave it for a later pass
    [ -d "$(eval echo "$ml")/loco_train" ] || continue
    [ -f "$SONIC/gear_sonic/config/exp/manager/universal_token/all_modes/$exp.yaml" ] || continue
    [ -e "$P3_DATA/jobs/ready/$exp" ] || continue
    if mkdir "$P3_DATA/jobs/$name.claimed" 2>/dev/null; then job=$name; break; fi
  done < "$queue"
  if [ -z "$job" ]; then
    # stop only when every job has finished: until then a job may still be re-queued (by
    # scripts/monitor.py after a crash) or become ready (data/configs still being made)
    open=$(grep -vE '^\s*(#|$)' "$queue" | awk '{print $1}' | while read -r n; do
             c="$P3_DATA/jobs/$n.claimed"
             [ -e "$c" ] && grep -q "^end=" "$c/info" 2>/dev/null || echo "$n"; done | wc -l)
    if [ "$open" -eq 0 ]; then echo "[worker $wid] $(date '+%F %T') every job has finished, stopping"; break; fi
    sleep 120; continue
  fi
  echo "worker=$wid gpu=$CUDA_VISIBLE_DEVICES start=$(date '+%F %T')" > "$P3_DATA/jobs/$job.claimed/info"
  echo "[worker $wid] $(date '+%F %T') $job on GPU $CUDA_VISIBLE_DEVICES: $exp $iters $rest"
  # <run>.evalonly (written by scripts/monitor.py when only the evaluation crashed): skip training
  if [ -e "$P3_DATA/jobs/$job.evalonly" ]; then export EVAL_ONLY=1; else export EVAL_ONLY=0; fi
  # eval keeps quoted overrides (lists, dicts) intact and expands $P3_DATA in the motion path
  eval "bash \"$P3/scripts/run_transfer.sh\" $exp $job $ml $iters $rest"
  rm -f "$P3_DATA/jobs/$job.evalonly"
  echo "end=$(date '+%F %T')" >> "$P3_DATA/jobs/$job.claimed/info"
  echo "[worker] $(date '+%F %T') $job finished"
done
