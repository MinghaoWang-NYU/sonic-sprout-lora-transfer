#!/usr/bin/env bash
# Refresh one robot's result files from its runs so far (finished or still training):
#   results/curves/<run>.csv          per-iteration training statistics (scripts/parse_train_log.py)
#   results/eval_<robot>.csv          every evaluated checkpoint (scripts/summarize_eval.py)
#   results/figures/<robot>_*.png/pdf learning curves and checkpoint metrics of the main methods
#   bash scripts/collect_results.sh <robot>      e.g. h2, h2p3, sprout
# Runs are named <robot>_<method>[_variant] (h2_m1, h2_m1_r4, h2p3_m1); the zero-shot runs (*_b0)
# have no training curve. The figures show the main methods at the first seed (m1 b1 b2 m3 m2).
set -euo pipefail
robot=$1
source /local_data/mw5945/project3/install/env.sh >/dev/null
cd "$P3"
mkdir -p results/curves results/figures

logs=()
for f in logs/train_sonic_p3_*_"${robot}"_*.log; do
  [ -e "$f" ] || continue
  run=${f#logs/train_sonic_p3_*_}; run=${run%.log}
  [[ "$run" == "${robot}"_* && "$run" != *_b0 ]] || continue
  # the experiment config of this robot's runs is sonic_p3_<robot> (h2p3 runs never use sonic_p3_h2)
  [[ "$f" == "logs/train_sonic_p3_${robot}_${run}.log" ]] || continue
  logs+=("$f")
done
[ ${#logs[@]} -gt 0 ] && python scripts/parse_train_log.py "${logs[@]}" --out results/curves

shopt -s nullglob
metrics=("$P3_DATA"/eval/"${robot}"_*/*/metrics_eval.json)
[ ${#metrics[@]} -gt 0 ] && python scripts/summarize_eval.py "${metrics[@]}" --csv "results/eval_${robot}.csv"

main=()
for m in m1 b1 b2 m3 m2; do
  [ -f "results/curves/${robot}_${m}.csv" ] && main+=("${robot}_${m}")
done
if [ ${#main[@]} -gt 0 ]; then
  python scripts/plot_results.py --robot "$robot" --runs "${main[@]}" --eval "results/eval_${robot}.csv"
fi
