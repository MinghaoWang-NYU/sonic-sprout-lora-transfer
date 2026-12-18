"""Small hooks called from SONIC's train/eval scripts (see sonic_patches/)."""

from __future__ import annotations

import os
from math import prod


def register_obs_layout(env) -> None:
    """Store the flat slice of every observation term of the policy and critic groups in
    env.config.obs.term_slices, so the embodiment adapter can rewrite them term by term."""
    om = env.env.observation_manager
    slices = {}
    for group in ("policy", "critic"):
        if group not in om.active_terms:
            continue
        start, rows = 0, []
        for name, dims in zip(om.active_terms[group], om.group_obs_term_dim[group]):
            size = int(prod(int(d) for d in dims))
            rows.append([name, start, start + size])
            start += size
        total = int(env.env.observation_space[group].shape[-1])
        if start != total:
            raise ValueError(f"[p3] {group}: term sizes sum to {start}, observation has {total}")
        slices[group] = rows
    env.config["obs"]["term_slices"] = slices


def save_init_checkpoint(trainer, env, save_dir) -> str:
    """Save the untrained model as model_step_000000.pt (used for zero-shot evaluation, B0)."""
    from gear_sonic.trl.callbacks.model_save_callback import ModelSaveCallback

    path = os.path.join(str(save_dir), "model_step_000000.pt")
    model = trainer.accelerator.unwrap_model(trainer.model)
    ModelSaveCallback.save_checkpoint(
        model, None, None, trainer.state, env.get_env_state_dict(), trainer.args, path
    )
    return path
