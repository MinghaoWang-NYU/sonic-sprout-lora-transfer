#!/usr/bin/env bash
# Start more GPU workers (scripts/worker.sh) as GPUs on the machine become idle, up to a cap, while a
# queue still has unclaimed jobs; then stop.
#   bash scripts/autoscale.sh <queue file> [max workers, default 5] [idle minutes, default 15]
# A GPU counts as idle when, at every check (once a minute) for that many minutes, its utilisation is
# under 5% and under 2 GB of its memory is in use. GPUs that already have a worker session (p3w<gpu>)
# are skipped. Each started worker runs in tmux session p3w<gpu> and logs to logs/worker_gpu<gpu>.log.
# Stop the scaler with `tmux kill-session -t p3scale`; running workers keep going (see worker.sh for
# stopping a worker after its current job).
set -uo pipefail
queue=$(realpath "$1"); max=${2:-5}; idle_min=${3:-15}
source /local_data/mw5945/project3/install/env.sh >/dev/null
cd "$P3"
declare -A idle
log() { echo "[autoscale] $(date '+%F %T') $*"; }
unclaimed() {
  grep -vE '^\s*(#|$)' "$queue" | awk '{print $1}' | while read -r n; do
    [ -e "$P3_DATA/jobs/$n.claimed" ] || echo "$n"; done | wc -l
}
log "queue $queue, at most $max workers, GPU idle for $idle_min min before use"
while true; do
  left=$(unclaimed)
  if [ "$left" -eq 0 ]; then log "no unclaimed jobs left, stopping"; break; fi
  running=$(tmux ls -F '#S' 2>/dev/null | grep -cE '^p3w[0-9]+$')
  while IFS=', ' read -r gpu util mem; do
    if tmux has-session -t "p3w$gpu" 2>/dev/null; then idle[$gpu]=0; continue; fi
    if [ "$util" -lt 5 ] && [ "$mem" -lt 2048 ]; then
      idle[$gpu]=$(( ${idle[$gpu]:-0} + 1 ))
    else
      idle[$gpu]=0
    fi
    if [ "${idle[$gpu]}" -ge "$idle_min" ] && [ "$running" -lt "$max" ] && [ "$left" -gt 0 ]; then
      log "GPU $gpu idle for $idle_min min: starting worker p3w$gpu ($left jobs unclaimed)"
      tmux new-session -d -s "p3w$gpu" \
        "cd $P3; export CUDA_VISIBLE_DEVICES=$gpu; bash scripts/worker.sh $queue 2>&1 | tee -a logs/worker_gpu$gpu.log"
      running=$((running + 1)); left=$((left - 1)); idle[$gpu]=0
    fi
  done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits)
  sleep 60
done
