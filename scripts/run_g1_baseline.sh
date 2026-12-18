#!/usr/bin/env bash
# Task 1 (reproduction) and the adapter check on G1, run one after another on one GPU:
#   1. the released SONIC checkpoint on the locomotion test set and on the random clip set;
#   2. the same weights wrapped in the embodiment adapter with the identity joint map (LoRA
#      initialised to zero), saved untrained and evaluated on the test set. Its metrics should
#      match step 1; any difference points to a bug in the observation/action plumbing.
set -uo pipefail
source /local_data/mw5945/project3/install/env.sh
ML=$P3_DATA/motion_lib_g1
EV=$P3_DATA/eval
REL=$SONIC/sonic_release/last.pt

bash "$P3/scripts/eval.sh" "$REL" "$ML/loco_test" "$EV/g1_release/loco_test"
bash "$P3/scripts/eval.sh" "$REL" "$ML/random_eval" "$EV/g1_release/random_eval"

# untrained adapter model -> <run dir>/model_step_000000.pt
bash "$P3/scripts/train.sh" sonic_p3_g1probe identity_init num_envs=16 +p3_save_init_only=true \
  ++manager_env.commands.motion.motion_lib_cfg.motion_file="$ML/loco_val"
init=$(ls -td "$P3_DATA"/runs/P3_G1_Probe/manager/universal_token/all_modes/sonic_p3_g1probe_identity_init-*/ | head -1)
bash "$P3/scripts/eval.sh" "$init/model_step_000000.pt" "$ML/loco_test" "$EV/g1_identity_adapter/loco_test"

python "$P3/scripts/summarize_eval.py" "$EV"/*/*/metrics_eval.json
