#!/usr/bin/env bash
# More transfer methods on H2, one after another on the same GPU, once the dry run (tmux p3h2)
# has finished: full fine-tuning (B1), learnable map + LoRA (M3), training from scratch (B2).
# Same 2,000-iteration budget as M1. B1 and B2 use SONIC's own fine-tuning learning rate
# (2e-5, KL-adaptive within 1e-5..2e-4); M3 uses the LoRA rate of the p3 configs.
#   CUDA_VISIBLE_DEVICES=<gpu> bash scripts/queue_h2.sh       (stop it with tmux kill-session)
set -uo pipefail
source /local_data/mw5945/project3/install/env.sh >/dev/null
while tmux has-session -t p3h2 2>/dev/null; do sleep 60; done
ML=$P3_DATA/motion_lib_h2
FULL_LR="++algo.config.actor_learning_rate=2e-5 ++algo.config.adaptive_lr_min=1e-5 ++algo.config.adaptive_lr_max=2e-4"
bash "$P3/scripts/run_transfer.sh" sonic_p3_h2 h2_b1 "$ML" 2000 p3.actor.train=full p3.critic.train=full $FULL_LR
bash "$P3/scripts/run_transfer.sh" sonic_p3_h2 h2_m3 "$ML" 2000 p3.map_mode=learn_map_init
bash "$P3/scripts/run_transfer.sh" sonic_p3_h2 h2_b2 "$ML" 2000 p3.sonic_weights=null \
  p3.actor.train=full p3.critic.train=full $FULL_LR
