"""LoRA for nn.Linear layers, plus helpers to inject it, freeze the rest and count parameters.

LoRALinear subclasses nn.Linear and keeps the original ``weight``/``bias`` names, so a
pretrained state dict loads into an injected model with ``strict=False`` (only the
``lora_A``/``lora_B`` keys are missing).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Linear):
    """y = W x + b + (alpha / r) * B (A x).  W, b frozen; A Kaiming-uniform, B zeros."""

    def __init__(self, in_features, out_features, bias=True, r=16, alpha=32.0, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.lora_A = nn.Parameter(torch.empty(self.r, in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    @classmethod
    def from_linear(cls, linear: nn.Linear, r: int, alpha: float) -> "LoRALinear":
        new = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            r=r,
            alpha=alpha,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            new.weight.copy_(linear.weight)
            if linear.bias is not None:
                new.bias.copy_(linear.bias)
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        return out + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)

    def merged_linear(self) -> nn.Linear:
        """Plain nn.Linear with the LoRA update folded into the weight (for export)."""
        lin = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None,
                        device=self.weight.device, dtype=self.weight.dtype)
        with torch.no_grad():
            lin.weight.copy_(self.weight + self.scaling * (self.lora_B @ self.lora_A))
            if self.bias is not None:
                lin.bias.copy_(self.bias)
        return lin

    def extra_repr(self) -> str:
        return super().extra_repr() + f", r={self.r}, alpha={self.alpha:g}"


@dataclass
class LoRATarget:
    """Where to put LoRA: every nn.Linear under ``prefix`` (layers="all"), or all but the
    first and last nn.Linear under it (layers="hidden")."""

    prefix: str
    layers: str = "all"


def _parse_targets(targets) -> list[LoRATarget]:
    out = []
    for t in targets:
        if isinstance(t, str):
            out.append(LoRATarget(prefix=t))
        else:
            out.append(LoRATarget(prefix=t["prefix"], layers=t.get("layers", "all")))
        if out[-1].layers not in ("all", "hidden"):
            raise ValueError(f"layers must be 'all' or 'hidden', got {out[-1].layers}")
    return out


def _set_submodule(root: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child, new)


def inject_lora(root: nn.Module, targets, r: int, alpha: float) -> list[str]:
    """Replace the selected nn.Linear modules of ``root`` with LoRALinear. Returns their names."""
    replaced = []
    for target in _parse_targets(targets):
        names = [
            n for n, m in root.named_modules()
            if type(m) is nn.Linear and (n == target.prefix or n.startswith(target.prefix + "."))
        ]
        if not names:
            raise ValueError(f"No nn.Linear found under '{target.prefix}'")
        if target.layers == "hidden":
            if len(names) < 3:
                raise ValueError(f"'{target.prefix}' has {len(names)} linear layers; 'hidden' needs >= 3")
            names = names[1:-1]
        for n in names:
            _set_submodule(root, n, LoRALinear.from_linear(root.get_submodule(n), r=r, alpha=alpha))
            replaced.append(n)
    return replaced


def merge_lora(root: nn.Module) -> int:
    """Fold every LoRALinear back into a plain nn.Linear in place. Returns the number merged."""
    names = [n for n, m in root.named_modules() if isinstance(m, LoRALinear)]
    for n in names:
        _set_submodule(root, n, root.get_submodule(n).merged_linear())
    return len(names)


def set_trainable(root: nn.Module, patterns) -> list[str]:
    """requires_grad=True only for parameters whose name matches one of the regex ``patterns``."""
    regs = [re.compile(p) for p in patterns]
    trainable = []
    for n, p in root.named_parameters():
        keep = any(r.search(n) for r in regs)
        p.requires_grad_(keep)
        if keep:
            trainable.append(n)
    return trainable


def count_params(root: nn.Module, prefix: str = "") -> tuple[int, int]:
    """(total, trainable) parameter counts, optionally restricted to names starting with prefix."""
    total = trainable = 0
    for n, p in root.named_parameters():
        if prefix and not n.startswith(prefix):
            continue
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable
