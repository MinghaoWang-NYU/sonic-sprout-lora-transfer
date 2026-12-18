"""Small hooks called from SONIC's train/eval scripts (see sonic_patches/)."""

from __future__ import annotations

import os
from math import prod


def check_robot_order(env) -> None:
    """Fail fast if the robot module's Isaac Lab joint or body order differs from the simulated
    articulation's. The module's index arrays convert the motion data (MuJoCo order), and the robot
    info the adapter reads (configs/robots/<robot>.json) is exported from it, so a different order
    would silently scramble references, observations and actions."""
    import importlib

    robot = env.env.scene["robot"]
    rtype = str(env.config["robot"]["type"])
    try:
        module = importlib.import_module(f"gear_sonic.envs.manager_env.robots.{rtype}")
    except ImportError:
        return
    up = rtype.upper()
    for attr, sim in ((f"{up}_ISAACLAB_DOF_NAMES", list(robot.data.joint_names)),
                      (f"{up}_ISAACLAB_JOINTS", list(robot.data.body_names))):
        ours = getattr(module, attr, None)
        if ours is not None and list(ours) != sim:
            raise ValueError(f"[p3] {attr} of robot module {rtype} differs from the simulated order:\n"
                             f"  module    {list(ours)}\n  simulated {sim}")


def register_obs_layout(env) -> None:
    """Store the flat slice of every observation term of the policy and critic groups in
    env.config.obs.term_slices, so the embodiment adapter can rewrite them term by term.
    Also checks the robot module's joint and body order against the simulation first."""
    check_robot_order(env)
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


def record_rollouts(env, out_dir) -> None:
    """Record every evaluation clip for replay as a video (scripts/render_rollouts.py).

    At each control step this stores the robot's root pose and joint angles after the step next to
    the reference motion's (the target of that step), from the start of the clip until its episode
    ends (clip finished or tracking lost). One <out_dir>/<clip>.npz per clip, written right after
    the im_eval callback saves its metrics (the evaluation script exits immediately after that).
    Positions are relative to the environment's origin; quaternions are wxyz; joints are in Isaac
    Lab order (joint_names).
    """
    from pathlib import Path

    import numpy as np
    import torch
    from gear_sonic.trl.callbacks.im_eval_callback import ImEvalCallback

    out = Path(str(out_dir))
    out.mkdir(parents=True, exist_ok=True)
    robot = env.env.scene["robot"]
    origins = env.env.scene.env_origins
    mc = env.motion_command
    n = env.env.num_envs
    frames: list[dict] = []
    st = {"keys": None, "clip_steps": None, "step": 0,
          "active": torch.ones(n, dtype=torch.bool), "end_step": torch.full((n,), -1),
          "timeout": torch.zeros(n, dtype=torch.bool)}
    orig_step = env.step

    def step(*args, **kwargs):
        if st["keys"] is None:  # motions are assigned by reset_all, before the first step
            keys = mc.motion_lib._motion_data_keys  # noqa: SLF001
            st["keys"] = [keys[i] for i in mc.motion_ids.cpu().tolist()]
            st["clip_steps"] = mc.motion_num_steps.cpu().clone()
        ref = ((mc.anchor_pos_w - origins).cpu(), mc.anchor_quat_w.cpu(), mc.joint_pos.cpu())
        result = orig_step(*args, **kwargs)
        dones = result[2].bool().cpu()
        tout = result[3].get("time_outs")
        tout = tout.bool().cpu() if tout is not None else torch.zeros_like(dones)
        # the post-step state of an environment that just finished is already its reset state
        frames.append({"live": st["active"] & ~dones,
                       "robot_root_pos": (robot.data.root_pos_w - origins).cpu(),
                       "robot_root_quat": robot.data.root_quat_w.cpu(),
                       "robot_joint_pos": robot.data.joint_pos.cpu(),
                       "ref_root_pos": ref[0], "ref_root_quat": ref[1], "ref_joint_pos": ref[2]})
        ended = st["active"] & dones
        st["end_step"][ended] = st["step"]
        st["timeout"][ended] = tout[ended]
        st["active"] &= ~dones
        st["step"] += 1
        return result

    def flush() -> None:
        if not frames:
            return
        stack = {k: torch.stack([f[k] for f in frames]) for k in frames[0]}
        names = np.array(list(robot.data.joint_names))
        written = set()
        for i, key in enumerate(st["keys"]):
            T = int(stack["live"][:, i].sum())  # live frames form a prefix
            if key in written or T == 0:
                continue
            arrays = {k: v[:T, i].numpy() for k, v in stack.items() if k != "live"}
            lost = bool(st["end_step"][i] >= 0 and not st["timeout"][i])
            np.savez_compressed(out / (str(key).replace("/", "__") + ".npz"), **arrays,
                                joint_names=names, dt=float(env.env.step_dt), clip=str(key),
                                tracking_lost=lost, clip_steps=int(st["clip_steps"][i]))
            if not written:  # the robot starts on the reference: both should agree at frame 0
                dq = float(np.abs(arrays["robot_joint_pos"][0] - arrays["ref_joint_pos"][0]).max())
                dot = float(abs((arrays["robot_root_quat"][0] * arrays["ref_root_quat"][0]).sum()))
                print(f"[p3] record check {key}: frame 0 joint gap {dq:.3f} rad, root quat |dot| {dot:.3f}",
                      flush=True)
            written.add(key)
        print(f"[p3] recorded {len(written)} clips to {out}", flush=True)  # the script exits next

    orig_save = ImEvalCallback.save_metrics_eval

    def save_metrics_eval(self, metrics_eval):
        orig_save(self, metrics_eval)
        flush()

    env.step = step
    ImEvalCallback.save_metrics_eval = save_metrics_eval
