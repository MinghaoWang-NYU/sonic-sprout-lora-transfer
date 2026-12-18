#!/usr/bin/env bash
# Human source motions for retargeting to a new robot: download the BONES-SEED SOMA BVH archive
# (uniform-proportion skeleton) and extract only the clips in the locomotion splits, keeping the
# <session>/<clip>.bvh layout.
# Usage (inside tmux on Maxwell):  bash scripts/prepare_soma_bvh.sh 2>&1 | tee $P3/logs/prepare_soma_bvh.log
set -euo pipefail
source /local_data/mw5945/project3/install/env.sh
RAW=$P3_DATA/raw/bones_seed
LISTS=$P3_DATA/lists
mkdir -p "$RAW"
cd "$RAW"

echo "=== $(date '+%F %T') download soma_uniform.tar.gz"
[ -f soma_uniform.tar.gz ] || python - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download("bones-studio/seed", "soma_uniform.tar.gz", repo_type="dataset", local_dir="."))
PY

echo "=== $(date '+%F %T') extract the locomotion clips"
cat "$LISTS"/loco_{train,val,test}_bvh_members.txt | sort -u > "$LISTS/bvh_members_all.txt"
missing=$(while read -r m; do [ -f "$m" ] || echo "$m"; done < "$LISTS/bvh_members_all.txt" | wc -l)
if [ "$missing" -gt 0 ]; then
  tar --use-compress-program=pigz -xf soma_uniform.tar.gz -T "$LISTS/bvh_members_all.txt" || echo "tar: some members were not found"
fi
echo "extracted $(find soma_uniform -name '*.bvh' | wc -l) BVH files ($(wc -l < "$LISTS/bvh_members_all.txt") listed)"
echo "=== $(date '+%F %T') done"
