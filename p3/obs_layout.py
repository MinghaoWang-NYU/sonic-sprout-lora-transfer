"""Rewrite flat observation vectors from the target robot's joint layout into the G1 layout.

SONIC's observation groups are flat vectors made of named terms (``policy`` and ``critic`` are
concatenations; ``tokenizer`` is parsed term by term by the UniversalTokenModule).  Only the
terms indexed by joint change size between robots; every other term is copied unchanged.

Joint-indexed terms and how their values are laid out (each block holds one value per joint):
    joint_pos                      history of joint positions relative to the default pose
    joint_vel                      history of joint velocities
    actions                        history of previous actions
    command_multi_future[_nonflat] reference joint positions for F future frames, then the
                                   F matching reference joint velocities (2F blocks in total)
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch

from p3.joint_map import JointMap

JOINT_TERMS: dict[str, tuple[str, ...]] = {
    "joint_pos": ("pos_rel",),
    "joint_vel": ("vel",),
    "actions": ("act",),
    "command_multi_future": ("pos_abs", "vel"),
    "command_multi_future_nonflat": ("pos_abs", "vel"),
    "command_multi_future_joint_pos": ("pos_abs",),
}

# Terms that index joints with hard-coded G1 joint ids or G1 body subsets.  They feed the teleop
# and SMPL encoders, which the Sprout configs switch off; refuse them instead of silently copying.
UNSUPPORTED_TERMS = {
    "command_multi_future_lower_body",
    "command_multi_future_lower_body_joint_pos",
    "joint_pos_multi_future_wrist_for_smpl",
    "joint_pos_multi_future_wrist_for_soma",
}


@dataclass(frozen=True)
class Segment:
    name: str
    start: int
    end: int
    kinds: tuple[str, ...] | None  # None = copy unchanged

    @property
    def size(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Plan:
    segments: tuple[Segment, ...]
    in_dim: int
    out_dim: int


def make_plan(term_slices, n_target: int, n_source: int) -> Plan:
    """``term_slices``: ordered [(name, start, end), ...] covering the flat vector."""
    segments = []
    out_dim = 0
    expect = 0
    for name, start, end in term_slices:
        start, end = int(start), int(end)
        if start != expect:
            raise ValueError(f"term '{name}' starts at {start}, expected {expect}")
        expect = end
        if name in UNSUPPORTED_TERMS:
            raise ValueError(f"observation term '{name}' uses G1-specific joint indices; drop it for this robot")
        kinds = JOINT_TERMS.get(name)
        size = end - start
        if kinds is None:
            out_dim += size
        else:
            if size % (n_target * len(kinds)):
                raise ValueError(f"term '{name}' has {size} values, not a multiple of "
                                 f"{len(kinds)} x {n_target} joints")
            out_dim += size // n_target * n_source
        segments.append(Segment(name, start, end, kinds))
    return Plan(tuple(segments), in_dim=expect, out_dim=out_dim)


def tokenizer_slices(group_obs_names, group_obs_dims) -> list[tuple[str, int, int]]:
    """Flat slices of the tokenizer group from its per-term shapes."""
    out, start = [], 0
    for name in group_obs_names:
        size = int(prod(int(d) for d in group_obs_dims[name]))
        out.append((name, start, start + size))
        start += size
    return out


def apply_plan(x: torch.Tensor, plan: Plan, joint_map: JointMap) -> torch.Tensor:
    """x[..., plan.in_dim] (target layout) -> [..., plan.out_dim] (G1 layout)."""
    if x.shape[-1] != plan.in_dim:
        raise ValueError(f"expected last dim {plan.in_dim}, got {x.shape[-1]}")
    pieces = []
    n_t = joint_map.n_target
    for seg in plan.segments:
        xs = x[..., seg.start:seg.end]
        if seg.kinds is None:
            pieces.append(xs)
            continue
        for part, kind in zip(xs.chunk(len(seg.kinds), dim=-1), seg.kinds):
            blocks = part.reshape(*part.shape[:-1], part.shape[-1] // n_t, n_t)
            pieces.append(joint_map.obs(blocks, kind).flatten(-2))
    return torch.cat(pieces, dim=-1)


def source_term_shape(name: str, target_shape, n_target: int, n_source: int) -> list[int]:
    """Shape a term has in the G1 layout (last dim rescaled for joint-indexed terms)."""
    shape = [int(d) for d in target_shape]
    if name in JOINT_TERMS:
        if shape[-1] % n_target:
            raise ValueError(f"term '{name}' last dim {shape[-1]} is not a multiple of {n_target}")
        shape[-1] = shape[-1] // n_target * n_source
    return shape
