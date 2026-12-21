"""
p5lora.py - minimal LoRA adapters added with forward hooks (no peft dependency; the shared venv stays as in P4).
Adapters are placed on the attention and MLP projections of the decoder layers in [first, last].
For P5, first = L + 1 (the steering layer L and everything below are frozen, so the emotion representation at L
cannot change during training).
"""
from __future__ import annotations

import math

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def hook(self, module, inp, out):
        x = inp[0].float()
        return out + ((x @ self.A.t()) @ self.B.t() * self.scale).to(out.dtype)


def add_lora(model, first: int, r: int = 8, alpha: float = 16.0, last: int | None = None):
    """Attach adapters to decoder layers first..last (inclusive). Returns (name -> LoRA dict, hook handles)."""
    layers = model.model.layers
    last = len(layers) - 1 if last is None else last
    mods, handles = {}, []
    for i in range(first, last + 1):
        for name, m in layers[i].named_modules():
            if isinstance(m, nn.Linear) and name.split(".")[-1] in TARGETS:
                lo = LoRA(m, r, alpha)
                mods[f"{i}.{name}"] = lo
                handles.append(m.register_forward_hook(lo.hook))
    return mods, handles


def lora_state(mods) -> dict:
    return {f"{k}.{p}": getattr(v, p).detach().cpu() for k, v in mods.items() for p in ("A", "B")}


def load_lora(model, path: str):
    """Re-attach adapters saved by train_lora.py; returns (mods, handles, meta)."""
    blob = torch.load(path, map_location="cpu")
    meta = blob["meta"]
    mods, handles = add_lora(model, meta["first"], meta["r"], meta["alpha"], meta.get("last"))
    for k, v in mods.items():
        v.A.data.copy_(blob["state"][f"{k}.A"]); v.B.data.copy_(blob["state"][f"{k}.B"])
        v.requires_grad_(False)
    return mods, handles, meta
