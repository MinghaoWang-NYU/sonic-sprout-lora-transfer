#!/usr/bin/env bash
# Retarget BONES-SEED SOMA BVH clips to a robot with NVIDIA SOMA Retargeter, headless batch mode.
#   bash scripts/retarget_bvh.sh <target> <member list> <output dir> [batch size] [extra robot dir]
# <target>       a retargeter robot name: unitree_g1, unitree_h2, ... or one registered under
#                [extra robot dir] (a folder holding <vendor>/<robot>/manifest.json)
# <member list>  lines like soma_uniform/bvh/<session>/<clip>.bvh, relative to $P3_DATA/raw/bones_seed
# Output: <output dir>/<session>/<clip>.csv (root in cm and degrees, joints in degrees, 120 fps).
set -euo pipefail
target=$1; list=$(realpath "$2"); out=$(realpath -m "$3"); bs=${4:-16}
extra=${5:+$(realpath "$5")}
source /local_data/mw5945/project3/install/env.sh >/dev/null   # (cds into the SONIC checkout)
RET=$P3/ext/soma-retargeter
SRC=$P3_DATA/raw/bones_seed
stage=$P3_DATA/tmp_bvh/$(basename "$list" .txt)
rm -rf "$stage"; mkdir -p "$stage" "$out"
n=0
while read -r m; do
  [ -n "$m" ] && [ -f "$SRC/$m" ] || continue
  s=$(basename "$(dirname "$m")"); mkdir -p "$stage/$s"; ln -sf "$SRC/$m" "$stage/$s/"; n=$((n+1))
done < "$list"
echo "[p3] $(date '+%F %T') retarget $n clips -> $target ($out), gpu=$CUDA_VISIBLE_DEVICES"

cfg=$P3_DATA/tmp_bvh/$(basename "$list" .txt)_$target.json
python - "$cfg" "$stage" "$out" "$bs" "$target" "$extra" <<'PY'
import json, sys
cfg, stage, out, bs, target, extra = sys.argv[1:]
json.dump({"import_folder": stage, "export_folder": out, "batch_size": int(bs),
           "retargeter": "Newton", "retarget_source": "soma", "retarget_target": target,
           "retarget_source_facing_direction": "Mujoco",
           "extra_robot_paths": [extra] if extra else []}, open(cfg, "w"), indent=2)
PY
cd "$RET"
env -u PYTHONPATH -u VIRTUAL_ENV UV_CACHE_DIR=/local_data/mw5945/cache/uv \
  UV_PYTHON_INSTALL_DIR=/local_data/mw5945/python \
  /local_data/mw5945/venvs/uvtool/bin/uv run python app/bvh_to_csv_converter.py --config "$cfg"
echo "[p3] $(date '+%F %T') wrote $(find "$out" -name '*.csv' | wc -l) CSV files"
