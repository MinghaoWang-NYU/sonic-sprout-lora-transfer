#!/usr/bin/env bash
# Bring a new robot into the transfer pipeline, stage by stage (what Sprout needs; dry-run: h2p3).
#   bash scripts/setup_robot.sh <name> <stage> [<stage> ...]
# Stages, in order:
#   mjcf      motion-library MJCF from the URDF (scripts/urdf_to_mjcf.py) when the lab gave no MJCF
#   module    SONIC robot module + assets (make_robot_module.py), registered by sonic_patches/apply.py
#   info      configs/robots/<name>.json: joint order, default pose, action scales (export_robot_info.py)
#   retarget  SOMA Retargeter setup (make_retarget_config.py), 8 check clips + side-by-side video with
#             BONES-SEED G1, then all locomotion clips
#   map       configs/mapping/g1_to_<name>.yaml from the joint axes in the calibration pose (the
#             retarget spec's zero_pose) + the paired check clips
#             (pairs from configs/mapping/pairs_<name>.yaml if present; once the map exists, the
#             draft goes to g1_to_<name>.draft.yaml)
#   data      motion library from the retargeted CSVs (prepare_robot_data.sh)
#   config    experiment config sonic_p3_<name> (make_exp_config.py), copied into SONIC
#   smoke     16 environments, 3 training iterations; on success marks the config ready for workers
#   b0        zero-shot evaluation of the untrained adapter (run_transfer.sh ... 0)
# Inputs: configs/robots/<name>_module.yaml, configs/robots/<name>_bodies.yaml, configs/retarget/<name>.yaml
set -euo pipefail
name=$1; shift
source /local_data/mw5945/project3/install/env.sh >/dev/null   # (cds into the SONIC checkout)
R=$P3
MOD=$R/configs/robots/${name}_module.yaml
BODIES=$R/configs/robots/${name}_bodies.yaml
RT=$R/configs/retarget/${name}.yaml
A=$SONIC/gear_sonic/data/assets/robot_description
RET=$R/ext/soma-retargeter
UP=$(echo "$name" | tr '[:lower:]' '[:upper:]')
yget() { python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
uvrun() {
  env -u PYTHONPATH -u VIRTUAL_ENV UV_CACHE_DIR=/local_data/mw5945/cache/uv \
    UV_PYTHON_INSTALL_DIR=/local_data/mw5945/python \
    /local_data/mw5945/venvs/uvtool/bin/uv --project "$RET" run --with pyyaml python "$@"
}
log() { echo "[setup $name] $(date '+%F %T') $*"; }

for stage in "$@"; do
  case $stage in
  mjcf)
    log "MJCF from URDF"
    python "$R/scripts/urdf_to_mjcf.py" "$(yget "$MOD" urdf)" "$(yget "$MOD" mjcf)" ;;
  module)
    log "robot module"
    python "$R/scripts/make_robot_module.py" "$MOD"
    python "$R/sonic_patches/apply.py" --sonic "$SONIC" ;;
  info)
    log "robot info"
    python "$R/scripts/export_robot_info.py" --sonic-root "$SONIC" \
      --module "gear_sonic/envs/manager_env/robots/$name.py" --cfg-var "${UP}_CFG" \
      --scale-var "${UP}_ACTION_SCALE" --mapping-var "${UP}_ISAACLAB_TO_MUJOCO_MAPPING" \
      --mjcf "gear_sonic/data/assets/robot_description/mjcf/$name.xml" --name "$name" \
      --out "$R/configs/robots/$name.json" ;;
  retarget)
    target=$(yget "$RT" name)
    log "SOMA Retargeter setup for $target"
    uvrun "$R/scripts/make_retarget_config.py" "$RT"
    bash "$R/scripts/retarget_bvh.sh" "$target" "$P3_DATA/lists/retarget_check8.txt" \
      "$P3_DATA/tmp_check/retarget_$target" 8 "$RET/assets/robotics"
    python "$R/scripts/csv_to_motion_lib.py" --mjcf "$A/mjcf/$name.xml" \
      --input "$P3_DATA/tmp_check/retarget_$target" --output "$P3_DATA/tmp_check/ml_$name" --workers 8
    mkdir -p "$R/results/videos"
    for c in 220721/step_rotate_idle_090_003__A034 220721/change_idle_left_to_idle_001__A036; do
      MUJOCO_GL=egl python "$R/scripts/render_motion.py" --seconds 6 \
        --out "$R/results/videos/check_${name}_$(basename "$c").mp4" \
        --robot "$A/mjcf/g1_29dof_rev_1_0.xml:$P3_DATA/motion_lib_g1/loco_test/$c.pkl" \
        --robot "$A/mjcf/$name.xml:$P3_DATA/tmp_check/ml_$name/$c.pkl"
    done
    bash "$R/scripts/retarget_bvh.sh" "$target" "$P3_DATA/lists/bvh_members_all.txt" \
      "$P3_DATA/retarget/$target" 32 "$RET/assets/robotics" ;;
  map)
    target=$(yget "$RT" name)
    log "joint map"
    pairs=(); [ -f "$R/configs/mapping/pairs_$name.yaml" ] && pairs=(--pairs "$R/configs/mapping/pairs_$name.yaml")
    out="$R/configs/mapping/g1_to_$name.yaml"
    [ -f "$out" ] && out="${out%.yaml}.draft.yaml"   # never overwrite a reviewed map
    python "$R/scripts/fit_joint_map.py" --source-info "$R/configs/robots/g1_model_12_dex.json" \
      --target-info "$R/configs/robots/$name.json" --source-mjcf "$A/mjcf/g1_29dof_rev_1_0.xml" \
      --target-mjcf "$A/mjcf/$name.xml" --source-csv "$P3_DATA/tmp_check/retarget_g1" \
      --target-csv "$P3_DATA/tmp_check/retarget_$target" --target-pose "$RT" "${pairs[@]}" \
      --suggest --out "$out" ;;
  data)
    target=$(yget "$RT" name)
    log "motion library"
    bash "$R/scripts/prepare_robot_data.sh" "$P3_DATA/retarget/$target" "$A/mjcf/$name.xml" \
      "$P3_DATA/motion_lib_$name" ;;
  config)
    log "experiment config"
    python "$R/scripts/make_exp_config.py" --name "$name" --mjcf "$name.xml" --body-map "$BODIES"
    python "$R/sonic_patches/apply.py" --sonic "$SONIC" ;;
  smoke)
    log "smoke test"
    rm -f "$P3_DATA/jobs/ready/sonic_p3_$name"
    set +e
    bash "$R/scripts/train.sh" "sonic_p3_$name" smoke num_envs=16 ++algo.config.num_learning_iterations=3 \
      "++manager_env.commands.motion.motion_lib_cfg.motion_file=$P3_DATA/motion_lib_$name/loco_val" \
      > "$R/logs/smoke_$name.log" 2>&1
    rc=$?
    set -e
    grep -aE "\[p3\]|Learning iteration|Mean rewards|Error|Traceback" "$R/logs/smoke_$name.log" | tail -20
    if [ $rc -ne 0 ] || ! grep -aq "Learning iteration 3 " "$R/logs/smoke_$name.log"; then
      log "smoke test FAILED (logs/smoke_$name.log)"; exit 1
    fi
    # queued jobs on this config start only after this marker exists (scripts/worker.sh)
    mkdir -p "$P3_DATA/jobs/ready" && touch "$P3_DATA/jobs/ready/sonic_p3_$name" ;;
  b0)
    log "zero-shot evaluation"
    bash "$R/scripts/run_transfer.sh" "sonic_p3_$name" "${name}_b0" "$P3_DATA/motion_lib_$name" 0 ;;
  *) echo "unknown stage $stage"; exit 1 ;;
  esac
done
log "done: $*"
