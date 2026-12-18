#!/usr/bin/env bash
# Dry run of the whole transfer pipeline on Unitree H2 (shipped with SONIC and SOMA Retargeter)
# while the Sprout model is not available: motion library from the retargeted CSVs, zero-shot
# adapter (B0) and joint map + LoRA (M1, 2,000 iterations).
#   CUDA_VISIBLE_DEVICES=<gpu> bash scripts/run_h2_dryrun.sh
set -uo pipefail
source /local_data/mw5945/project3/install/env.sh >/dev/null
ML=$P3_DATA/motion_lib_h2
[ -d "$ML/loco_test" ] || bash "$P3/scripts/prepare_robot_data.sh" "$P3_DATA/retarget/unitree_h2" \
  "$SONIC/gear_sonic/data/assets/robot_description/mjcf/h2.xml" "$ML"
bash "$P3/scripts/run_transfer.sh" sonic_p3_h2 h2_b0 "$ML" 0
bash "$P3/scripts/run_transfer.sh" sonic_p3_h2 h2_m1 "$ML" 2000
