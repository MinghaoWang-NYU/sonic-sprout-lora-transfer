"""Apply this project's small, idempotent edits to a GR00T-WholeBodyControl checkout.

    python sonic_patches/apply.py --sonic ext/GR00T-WholeBodyControl

Edits (each guarded by a "[p3]" marker, so running twice changes nothing):
  1. train_agent_trl.py  record per-term observation slices before the policy is built
                         (p3.sonic_hooks.register_obs_layout), and support p3_save_init_only=true
                         (save the untrained model for zero-shot evaluation, then exit)
  2. eval_agent_trl.py   record the same slices before the policy is built
  3. new robots          every sonic_patches/robots/<name>.py is copied into
                         gear_sonic/envs/manager_env/robots/, imported in robots/__init__.py and in
                         modular_tracking_env_cfg.py, added to robot_mapping, and given an order
                         converter class; its URDF/MJCF assets come from sonic_patches/assets/
  4. config files        sonic_patches/config/** is copied into gear_sonic/config/
"""

from __future__ import annotations

import argparse
import filecmp
import os
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "[p3]"


def atomic_write(path: Path, text: str) -> None:
    """Write via a temporary file and a rename, so that a run starting up meanwhile (another GPU
    worker) never reads a half-written file."""
    tmp = path.with_name(path.name + ".p3tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_copy(src: Path, dst: Path) -> bool:
    """Copy src to dst the same way, and only when dst does not already hold the same bytes."""
    if dst.exists() and filecmp.cmp(src, dst, shallow=False):
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".p3tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return True


def insert_before(path: Path, anchor: str, block: str, tag: str) -> bool:
    text = path.read_text()
    if f"{MARK} {tag}" in text:
        return False
    idx = text.find(anchor)
    if idx < 0:
        raise RuntimeError(f"{path}: anchor not found: {anchor!r}")
    line_start = text.rfind("\n", 0, idx) + 1
    atomic_write(path, text[:line_start] + block + text[line_start:])
    return True


def patch_scripts(sonic: Path) -> list[str]:
    done = []
    train = sonic / "gear_sonic" / "train_agent_trl.py"
    if insert_before(train, "        policy = custom_instantiate(",
                     "        # [p3] obs-layout: per-term observation slices for the embodiment adapter\n"
                     "        from p3.sonic_hooks import register_obs_layout\n"
                     "        register_obs_layout(env)\n\n", "obs-layout"):
        done.append("train_agent_trl.py: obs-layout")
    if insert_before(train, "    # Training loop",
                     "    # [p3] save-init: save the untrained model (zero-shot evaluation) and exit\n"
                     "    if config.get(\"p3_save_init_only\", False):\n"
                     "        from p3.sonic_hooks import save_init_checkpoint\n"
                     "        print(f\"[p3] saved {save_init_checkpoint(trainer, env, experiment_save_dir)}\")\n"
                     "        os._exit(0)\n\n", "save-init"):
        done.append("train_agent_trl.py: save-init")
    ev = sonic / "gear_sonic" / "eval_agent_trl.py"
    if insert_before(ev, "    policy = trl_utils_common.custom_instantiate(",
                     "    # [p3] obs-layout: per-term observation slices for the embodiment adapter\n"
                     "    from p3.sonic_hooks import register_obs_layout\n"
                     "    register_obs_layout(env)\n\n", "obs-layout"):
        done.append("eval_agent_trl.py: obs-layout")
    if insert_before(ev, "    policy = trl_utils_common.custom_instantiate(",
                     "    # [p3] record-rollouts: robot and reference trajectories of each clip (videos)\n"
                     "    if config.get(\"p3_record_dir\", None):\n"
                     "        from p3.sonic_hooks import record_rollouts\n"
                     "        record_rollouts(env, config.p3_record_dir)\n\n", "record-rollouts"):
        done.append("eval_agent_trl.py: record-rollouts")
    cb = sonic / "gear_sonic" / "trl" / "callbacks" / "im_eval_callback.py"
    g1_bodies = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
                 "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
                 "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
                 "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"]
    if insert_before(cb, "                # Get indices for subsets",
                     "                # [p3] eval-body-names: the subsets above use G1 body names; robots set up\n"
                     "                # by scripts/make_exp_config.py list the same bodies in G1's order\n"
                     f"                _p3_g1_bodies = {g1_bodies!r}\n"
                     "                if list(body_names) != _p3_g1_bodies and len(body_names) == len(_p3_g1_bodies):\n"
                     "                    _p3_name = dict(zip(_p3_g1_bodies, body_names))\n"
                     "                    legs_subset_names = [_p3_name[n] for n in legs_subset_names]\n"
                     "                    vr_3points_subset_names = [_p3_name[n] for n in vr_3points_subset_names]\n"
                     "                    other_upper_bodies_subset_names = [\n"
                     "                        _p3_name[n] for n in other_upper_bodies_subset_names]\n"
                     "                    foot_subset_names = [_p3_name[n] for n in foot_subset_names]\n",
                     "eval-body-names"):
        done.append("im_eval_callback.py: eval-body-names")
    return done


def register_robot(sonic: Path, name: str) -> list[str]:
    """Register sonic_patches/robots/<name>.py; the module must define <NAME>_CFG,
    <NAME>_ACTION_SCALE, <NAME>_ISAACLAB_TO_MUJOCO_MAPPING, <NAME>_ISAACLAB_JOINTS,
    <NAME>_{ISAACLAB_TO_MUJOCO,MUJOCO_TO_ISAACLAB}_{DOF,BODY}, VR_3POINTS_BODY_NAMES, FOOT_BODY_NAMES."""
    up = name.upper()
    done = []
    robots = sonic / "gear_sonic" / "envs" / "manager_env" / "robots"
    if atomic_copy(HERE / "robots" / f"{name}.py", robots / f"{name}.py"):
        done.append(f"robots/{name}.py copied")

    init = robots / "__init__.py"
    line = f"from gear_sonic.envs.manager_env.robots.{name} import *  # noqa: F401,F403  {MARK} robot-{name}\n"
    if f"{MARK} robot-{name}" not in init.read_text():
        atomic_write(init, init.read_text() + line)
        done.append("robots/__init__.py")

    cfg = sonic / "gear_sonic" / "envs" / "manager_env" / "modular_tracking_env_cfg.py"
    text = cfg.read_text()
    if f"{MARK} robot-{name}" not in text:
        text = re.sub(r"^from gear_sonic\.envs\.manager_env\.robots import (.+)$",
                      lambda m: f"{m.group(0)}\nfrom gear_sonic.envs.manager_env.robots import {name}  # {MARK} robot-{name}",
                      text, count=1, flags=re.M)
        entry = (f"            \"{name}\": {{  # {MARK} robot-{name}\n"
                 f"                \"robot_cfg\": {name}.{up}_CFG,\n"
                 f"                \"action_scale\": {name}.{up}_ACTION_SCALE,\n"
                 f"                \"isaaclab_to_mujoco_mapping\": {name}.{up}_ISAACLAB_TO_MUJOCO_MAPPING,\n"
                 f"            }},\n")
        anchor = "        robot_mapping = {\n"
        if anchor not in text:
            raise RuntimeError("robot_mapping not found in modular_tracking_env_cfg.py")
        text = text.replace(anchor, anchor + entry, 1)
        atomic_write(cfg, text)
        done.append("modular_tracking_env_cfg.py")

    conv = sonic / "gear_sonic" / "trl" / "utils" / "order_converter.py"
    text = conv.read_text()
    if f"{MARK} robot-{name}" not in text:
        cls = name.capitalize() + "Converter"
        block = (
            f"\n\nclass {cls}(IsaacLabMuJoCoConverter):  # {MARK} robot-{name}\n"
            f"    \"\"\"{name} joint/body order converter between IsaacLab and MuJoCo conventions.\"\"\"\n\n"
            f"    def __init__(self):\n"
            f"        from gear_sonic.envs.manager_env.robots import {name} as r\n\n"
            f"        self.JOINT_NAMES = r.{up}_ISAACLAB_JOINTS\n"
            f"        self.DOF_MAPPINGS = {{(\"isaaclab\", \"mujoco\"): r.{up}_ISAACLAB_TO_MUJOCO_DOF,\n"
            f"                             (\"mujoco\", \"isaaclab\"): r.{up}_MUJOCO_TO_ISAACLAB_DOF}}\n"
            f"        self.BODY_MAPPINGS = {{(\"isaaclab\", \"mujoco\"): r.{up}_ISAACLAB_TO_MUJOCO_BODY,\n"
            f"                              (\"mujoco\", \"isaaclab\"): r.{up}_MUJOCO_TO_ISAACLAB_BODY}}\n"
            f"        self.VR_3POINTS_BODY_NAMES = r.VR_3POINTS_BODY_NAMES\n"
            f"        self.FOOT_BODY_NAMES = r.FOOT_BODY_NAMES\n"
        )
        anchor = "\n\ndef load_qpos_from_csv"
        if anchor not in text:
            raise RuntimeError("order_converter.py anchor not found")
        atomic_write(conv, text.replace(anchor, block + anchor, 1))
        done.append(f"order_converter.py: {cls}")

    assets = HERE / "assets"
    if assets.exists():
        dst = sonic / "gear_sonic" / "data" / "assets" / "robot_description"
        for sub in ("urdf", "mjcf"):
            if (assets / sub).exists():
                n = sum(atomic_copy(f, dst / sub / f.relative_to(assets / sub))
                        for f in sorted((assets / sub).rglob("*")) if f.is_file())
                if n:
                    done.append(f"assets/{sub}: {n} files updated")
    return done


def copy_configs(sonic: Path) -> list[str]:
    src = HERE / "config"
    if not src.exists():
        return []
    dst = sonic / "gear_sonic" / "config"
    n = sum(atomic_copy(p, dst / p.relative_to(src)) for p in sorted(src.rglob("*.yaml")))
    return [f"config: {n} yaml files updated"] if n else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sonic", required=True, help="path of the GR00T-WholeBodyControl checkout")
    args = ap.parse_args()
    sonic = Path(args.sonic).resolve()
    done = patch_scripts(sonic)
    for robot in sorted((HERE / "robots").glob("*.py")) if (HERE / "robots").exists() else []:
        done += register_robot(sonic, robot.stem)
    done += copy_configs(sonic)
    print("\n".join(done) if done else "already patched")


if __name__ == "__main__":
    main()
