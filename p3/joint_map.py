"""Joint-level mapping between a new robot and the G1 joint slots the pretrained SONIC policy uses.

Convention, per mapped pair (G1 slot k  <->  target joint j):
    q_t = sign * q_g1 + offset                      (absolute joint angles, rad)
Each robot also has a default pose d and an action scale s, with
    joint target = d + s * action                   (SONIC / Isaac Lab JointPositionAction).

From these the map between the two robots' quantities is affine:
    reference positions (absolute):  q_g1   = sign * q_t - sign * offset
    joint positions rel. to default: r_g1   = sign * r_t + [sign * (d_t - offset) - d_g1]
    joint velocities:                v_g1   = sign * v_t
    previous actions:                a_g1   = (a_t - c) / k
    policy output -> target action:  a_t    = k * a_g1 + c
with k = sign * s_g1 / s_t and c = (sign * d_g1 + offset - d_t) / s_t.
G1 slots without a target joint read as "at the G1 default" (relative 0, absolute d_g1, velocity 0,
action 0); target joints without a G1 slot are held at their own default (action 0).

Modes:
    fixed           matrices are buffers built from the hand-written mapping   (M1, B0, B1, B2)
    learn_map_init  learnable matrices initialised from the mapping            (M3)
    learn_random    learnable matrices with random init, no mapping knowledge  (M2)
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml

KINDS = ("pos_abs", "pos_rel", "vel", "act")


def load_robot_info(path) -> dict:
    with open(path) as f:
        info = json.load(f)
    for key in ("joint_names", "default_joint_pos", "action_scale"):
        if key not in info:
            raise KeyError(f"{path}: missing '{key}'")
    return info


def load_mapping(path) -> dict:
    with open(path) as f:
        mapping = yaml.safe_load(f)
    if "joints" not in mapping:
        raise KeyError(f"{path}: missing 'joints'")
    return mapping


def build_fixed_maps(source_info: dict, target_info: dict, mapping: dict) -> dict[str, torch.Tensor]:
    """Dense matrices/biases of the fixed mapping (see module docstring)."""
    src = list(source_info["joint_names"])
    tgt = list(target_info["joint_names"])
    n_s, n_t = len(src), len(tgt)
    t_index = {n: i for i, n in enumerate(tgt)}
    joints = mapping["joints"]

    missing = [n for n in src if n not in joints]
    if missing:
        raise KeyError(f"mapping has no entry for source joints: {missing}")
    unknown = [n for n in joints if n not in src]
    if unknown:
        raise KeyError(f"mapping lists joints the source robot does not have: {unknown}")

    S = torch.zeros(n_s, n_t)
    b_abs = torch.zeros(n_s)
    b_rel = torch.zeros(n_s)
    W_act = torch.zeros(n_s, n_t)
    b_act = torch.zeros(n_s)
    W_out = torch.zeros(n_t, n_s)
    c = torch.zeros(n_t)
    used = {}
    for k, name in enumerate(src):
        entry = joints[name] or {}
        d_s = float(source_info["default_joint_pos"].get(name, 0.0))
        s_s = float(source_info["action_scale"][name])
        tname = entry.get("target")
        if tname is None:
            b_abs[k] = d_s
            continue
        if tname not in t_index:
            raise KeyError(f"mapping target '{tname}' (for {name}) is not a joint of the target robot")
        if tname in used:
            raise ValueError(f"target joint '{tname}' is mapped from both {used[tname]} and {name}")
        used[tname] = name
        j = t_index[tname]
        sign = float(entry.get("sign", 1))
        if sign not in (1.0, -1.0):
            raise ValueError(f"sign for {name} must be +1 or -1, got {sign}")
        off = float(entry.get("offset", 0.0))
        d_t = float(target_info["default_joint_pos"].get(tname, 0.0))
        s_t = float(target_info["action_scale"][tname])
        kk = sign * s_s / s_t
        cc = (sign * d_s + off - d_t) / s_t
        S[k, j] = sign
        b_abs[k] = -sign * off
        b_rel[k] = sign * (d_t - off) - d_s
        W_act[k, j] = 1.0 / kk
        b_act[k] = -cc / kk
        W_out[j, k] = kk
        c[j] = cc
    return {"W_pos": S, "W_vel": S.clone(), "b_abs": b_abs, "b_rel": b_rel,
            "W_act": W_act, "b_act": b_act, "W_out": W_out, "c": c}


class JointMap(nn.Module):
    """Maps joint-indexed observations target->G1 and actions G1->target."""

    def __init__(self, source_info: dict, target_info: dict, mapping: dict | None,
                 mode: str = "fixed", min_std: float = 1e-3, seed: int = 0):
        super().__init__()
        if mode not in ("fixed", "learn_map_init", "learn_random"):
            raise ValueError(f"unknown JointMap mode '{mode}'")
        self.mode = mode
        self.n_source = len(source_info["joint_names"])
        self.n_target = len(target_info["joint_names"])
        self.source_joint_names = list(source_info["joint_names"])
        self.target_joint_names = list(target_info["joint_names"])
        self.min_std = float(min_std)

        if mode == "learn_random":
            g = torch.Generator().manual_seed(seed)
            n_s, n_t = self.n_source, self.n_target
            maps = {
                "W_pos": torch.randn(n_s, n_t, generator=g) / n_t ** 0.5,
                "W_vel": torch.randn(n_s, n_t, generator=g) / n_t ** 0.5,
                "b_abs": torch.zeros(n_s),
                "b_rel": torch.zeros(n_s),
                "W_act": torch.randn(n_s, n_t, generator=g) / n_t ** 0.5,
                "b_act": torch.zeros(n_s),
                "W_out": torch.randn(n_t, n_s, generator=g) / n_s ** 0.5,
                "c": torch.zeros(n_t),
            }
        else:
            if mapping is None:
                raise ValueError(f"mode '{mode}' needs a mapping")
            maps = build_fixed_maps(source_info, target_info, mapping)

        for name, value in maps.items():
            if mode == "fixed":
                self.register_buffer(name, value)
            else:
                setattr(self, name, nn.Parameter(value))
        # Target joints that no G1 slot drives (for fixed / map-init modes): held at default.
        self.register_buffer("target_is_mapped", (maps["W_out"].abs().sum(dim=1) > 0))

    # ---- observations: target -> G1 slots --------------------------------------------------
    def obs(self, x: torch.Tensor, kind: str) -> torch.Tensor:
        """x[..., n_target] -> [..., n_source]."""
        if kind == "pos_abs":
            return x @ self.W_pos.T + self.b_abs
        if kind == "pos_rel":
            return x @ self.W_pos.T + self.b_rel
        if kind == "vel":
            return x @ self.W_vel.T
        if kind == "act":
            return x @ self.W_act.T + self.b_act
        raise ValueError(f"unknown kind '{kind}'")

    # ---- actions: G1 slots -> target -----------------------------------------------------------
    def action(self, a_source: torch.Tensor) -> torch.Tensor:
        """Policy mean in G1 slots [..., n_source] -> target action [..., n_target]."""
        return a_source @ self.W_out.T + self.c

    def action_std(self, std_source: torch.Tensor) -> torch.Tensor:
        """Per-joint std of the target action (variance propagated through W_out, floored)."""
        var = (self.W_out ** 2) @ (std_source ** 2)
        return var.clamp_min(self.min_std ** 2).sqrt()

    def extra_repr(self) -> str:
        return f"mode={self.mode}, target_joints={self.n_target}, source_slots={self.n_source}"


def joint_map_from_files(source_info_path, target_info_path, mapping_path, mode="fixed", **kw) -> JointMap:
    mapping = load_mapping(mapping_path) if mapping_path else None
    return JointMap(load_robot_info(source_info_path), load_robot_info(target_info_path), mapping, mode=mode, **kw)


def resolve(path, base: str | Path | None = None) -> Path:
    p = Path(path)
    return p if p.is_absolute() or base is None else Path(base) / p
