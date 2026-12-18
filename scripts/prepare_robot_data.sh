#!/usr/bin/env bash
# Motion library for a new robot from its retargeted CSVs (scripts/retarget_bvh.sh output):
# split by the locomotion clip lists, convert with scripts/csv_to_motion_lib.py (joint axes from the
# robot's MJCF) and drop infeasible clips with SONIC's filter, as for G1.
#   bash scripts/prepare_robot_data.sh <retargeted CSV dir> <robot MJCF> <output dir>
# e.g. bash scripts/prepare_robot_data.sh $P3_DATA/retarget/unitree_h2 \
#        $SONIC/gear_sonic/data/assets/robot_description/mjcf/h2.xml $P3_DATA/motion_lib_h2
set -euo pipefail
csv=$(realpath "$1"); mjcf=$(realpath "$2"); out=$(realpath -m "$3")
source /local_data/mw5945/project3/install/env.sh >/dev/null   # (cds into the SONIC checkout)
LISTS=$P3_DATA/lists
mkdir -p "$out"
for split in loco_train loco_val loco_test; do
  stage=$P3_DATA/tmp_csv/$(basename "$out")_$split
  rm -rf "$stage"; mkdir -p "$stage"
  n=0
  # soma_uniform/bvh/<session>/<clip>.bvh -> <session>/<clip>.csv
  while read -r m; do
    [ -n "$m" ] || continue
    s=$(basename "$(dirname "$m")"); c=$(basename "$m" .bvh).csv
    [ -f "$csv/$s/$c" ] || continue
    mkdir -p "$stage/$s"; ln -sf "$csv/$s/$c" "$stage/$s/$c"; n=$((n+1))
  done < "$LISTS/${split}_bvh_members.txt"
  echo "[p3] $split: $n of $(wc -l < "$LISTS/${split}_bvh_members.txt") clips retargeted"
  python "$P3/scripts/csv_to_motion_lib.py" --mjcf "$mjcf" --input "$stage" \
      --output "$out/${split}_raw" --fps 30 --fps_source 120 --workers 16
  python gear_sonic/data_process/filter_and_copy_bones_data.py \
      --source "$out/${split}_raw" --dest "$out/$split" --workers 16 | tail -3
  echo "[p3] $split: $(find "$out/${split}_raw" -name '*.pkl' | wc -l) converted, $(find "$out/$split" -name '*.pkl' | wc -l) kept"
done
