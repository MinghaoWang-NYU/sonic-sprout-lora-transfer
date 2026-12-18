"""Export a SONIC robot config (joint order, default pose, action scales) to JSON, without Isaac Sim.

The robot module (gear_sonic/envs/manager_env/robots/<robot>.py) is executed with stub
isaaclab classes that only record their arguments. The Isaac Lab joint order is rebuilt from
the MJCF joint order and the module's mujoco_to_isaaclab_dof mapping.

Example:
    python scripts/export_robot_info.py --sonic-root ext/GR00T-WholeBodyControl \
        --module gear_sonic/envs/manager_env/robots/g1.py \
        --cfg-var G1_CYLINDER_MODEL_12_DEX_CFG --scale-var G1_MODEL_12_ACTION_SCALE \
        --mapping-var G1_ISAACLAB_TO_MUJOCO_MAPPING \
        --mjcf gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml \
        --name g1_model_12_dex --out configs/robots/g1_model_12_dex.json
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import runpy
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path


class _AnyCfg:
    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)

    def replace(self, **kwargs):
        new = copy.copy(self)
        new.__dict__.update(kwargs)
        return new


class _AnyCfgMeta(type):
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _stub_class(name)


def _stub_class(name):
    return _AnyCfgMeta(name, (_AnyCfg,), {})


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _stub_class(name)


def install_isaaclab_stubs():
    for name in ("isaaclab", "isaaclab.actuators", "isaaclab.assets", "isaaclab.assets.articulation",
                 "isaaclab.sim", "isaaclab.utils"):
        sys.modules[name] = _StubModule(name)
    sys.modules["isaaclab"].sim = sys.modules["isaaclab.sim"]
    sys.modules["isaaclab"].actuators = sys.modules["isaaclab.actuators"]
    sys.modules["isaaclab"].assets = sys.modules["isaaclab.assets"]
    sys.modules["isaaclab.assets"].articulation = sys.modules["isaaclab.assets.articulation"]


def mjcf_joint_names(path) -> list[str]:
    """Hinge/slide joint names in MJCF tree order (the free joint is skipped)."""
    root = ET.parse(path).getroot()
    names = []
    for j in root.iter("joint"):
        if j.get("type", "hinge") in ("hinge", "slide") and j.get("name"):
            names.append(j.get("name"))
    return names


def resolve(patterns: dict, names: list[str], default=None) -> dict[str, float]:
    """Isaac Lab-style regex dict -> per-joint value (each joint matches at most one key)."""
    out = {}
    for n in names:
        hits = [k for k in patterns if re.fullmatch(k, n)]
        if len(hits) > 1:
            raise ValueError(f"joint {n} matches several keys: {hits}")
        if hits:
            out[n] = float(patterns[hits[0]])
        elif default is not None:
            out[n] = float(default)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sonic-root", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--cfg-var", required=True)
    ap.add_argument("--scale-var", required=True)
    ap.add_argument("--mapping-var", required=True)
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.sonic_root)
    install_isaaclab_stubs()
    ns = runpy.run_path(str(root / args.module))
    cfg = ns[args.cfg_var]
    scale_patterns = ns[args.scale_var]
    mapping = ns[args.mapping_var]

    mj_names = mjcf_joint_names(root / args.mjcf)
    m2i = mapping["mujoco_to_isaaclab_dof"]
    if len(m2i) != len(mj_names):
        raise ValueError(f"MJCF has {len(mj_names)} joints, mapping has {len(m2i)}")
    isaaclab_names = [mj_names[i] for i in m2i]

    defaults = resolve(cfg.init_state.joint_pos, isaaclab_names, default=0.0)
    scales = resolve(scale_patterns, isaaclab_names)
    missing = [n for n in isaaclab_names if n not in scales]
    if missing:
        raise ValueError(f"no action scale for {missing}")

    effort, stiffness = {}, {}
    for act in cfg.actuators.values():
        names = [n for n in isaaclab_names if any(re.fullmatch(e, n) for e in act.joint_names_expr)]
        for attr, store in (("effort_limit_sim", effort), ("stiffness", stiffness)):
            val = getattr(act, attr, None)
            if isinstance(val, dict):
                store.update(resolve(val, names))
            elif val is not None:
                store.update({n: float(val) for n in names})

    info = {
        "robot": args.name,
        "source_module": args.module,
        "mjcf": args.mjcf,
        "joint_names": isaaclab_names,
        "mujoco_joint_names": mj_names,
        "mujoco_to_isaaclab_dof": list(m2i),
        "isaaclab_to_mujoco_dof": list(mapping["isaaclab_to_mujoco_dof"]),
        "default_joint_pos": defaults,
        "action_scale": scales,
        "effort_limit": effort,
        "stiffness": stiffness,
        "init_root_height": float(cfg.init_state.pos[2]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(info, f, indent=2)
    print(f"wrote {args.out}: {len(isaaclab_names)} joints")


if __name__ == "__main__":
    main()
