#!/usr/bin/env bash
# G1 reference motions for the reproduction (task 1): download the BONES-SEED G1 CSVs, extract only
# the selected clips, convert them to SONIC's motion-library format and run SONIC's filter.
# Usage (inside tmux on Maxwell):  bash scripts/prepare_g1_data.sh 2>&1 | tee $P3/logs/prepare_g1_data.log
set -euo pipefail
source /local_data/mw5945/project3/install/env.sh
RAW=$P3_DATA/raw/bones_seed
LISTS=$P3_DATA/lists
OUT=$P3_DATA/motion_lib_g1
mkdir -p "$RAW" "$OUT"

echo "=== $(date '+%F %T') download g1.tar.gz"
cd "$RAW"
[ -f g1.tar.gz ] || python - <<'EOF'
from huggingface_hub import hf_hub_download
print(hf_hub_download("bones-studio/seed", "g1.tar.gz", repo_type="dataset", local_dir="."))
EOF

echo "=== $(date '+%F %T') extract the selected clips"
cat "$LISTS"/loco_{train,val,test}_g1_members.txt "$LISTS"/random_eval_g1_members.txt | sort -u > "$LISTS/g1_members_all.txt"
# archive members are stored as g1/csv/<session>/<clip>.csv, the same paths as in the metadata
missing=$(while read -r m; do [ -f "$m" ] || echo "$m"; done < "$LISTS/g1_members_all.txt" | wc -l)
if [ "$missing" -gt 0 ]; then
  # one pass over the whole archive; tar exits non-zero if a listed member is absent
  tar --use-compress-program=pigz -xf g1.tar.gz -T "$LISTS/g1_members_all.txt" || echo "tar: some members were not found"
fi
echo "extracted $(find g1/csv -name '*.csv' | wc -l) CSV files ($(wc -l < "$LISTS/g1_members_all.txt") listed)"

echo "=== $(date '+%F %T') convert + filter, one split at a time"
cd "$SONIC"
for split in loco_train loco_val loco_test random_eval; do
  stage=$P3_DATA/tmp_csv/$split
  rm -rf "$stage"; mkdir -p "$stage"
  # keep the session folders: the converter runs one worker per session folder
  while read -r member; do
    [ -n "$member" ] && [ -f "$RAW/$member" ] || continue
    session=$(basename "$(dirname "$member")")
    mkdir -p "$stage/$session" && ln -sf "$RAW/$member" "$stage/$session/$(basename "$member")"
  done < "$LISTS/${split}_g1_members.txt"
  python gear_sonic/data_process/convert_soma_csv_to_motion_lib.py \
      --input "$stage" --output "$OUT/${split}_raw" --fps 30 --fps_source 120 --individual --num_workers 16
  python gear_sonic/data_process/filter_and_copy_bones_data.py \
      --source "$OUT/${split}_raw" --dest "$OUT/$split" --workers 16
  echo "$split: $(find "$OUT/${split}_raw" -name '*.pkl' | wc -l) converted, $(find "$OUT/$split" -name '*.pkl' | wc -l) kept"
done
echo "=== $(date '+%F %T') done"
