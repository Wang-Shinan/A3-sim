"""Rank-bounded LoRA overlays on the REKI action expert's attention projections.

Only the adapter matrices are trainable; wrapped base Linear weights stay
frozen, so the deployed bundle is the pristine base plus a small overlay.
The probe implementation lives in storage/rl/lora_fpo_probe_v1; this module is
the production version wired into the runtime.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_TARGETS = (
    "self_attn.q_proj",
    "self_attn.v_proj",
    "cross_attn.q_proj",
    "cross_attn.v_proj",
)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base, nn.Linear) or rank <= 0:
            raise ValueError("LoRA requires Linear and positive rank")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        original = self.base(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return original + delta.to(original.dtype)


def install_lora(flow_model, *, rank, alpha, targets=DEFAULT_TARGETS):
    """Replace selected expert projections with LoRA-wrapped modules.

    Mutates the action expert in place; B starts at zero so behavior is exactly
    the frozen base until the first update. Returns {name: LoRALinear} keyed by
    'layers.<i>.<target>'.
    """
    flow_model.requires_grad_(False)
    expert = flow_model.vlm_with_expert.action_expert
    modules = {}
    for index, layer in enumerate(expert.layers):
        for target in targets:
            parent_name, leaf = target.split(".")
            parent = getattr(layer, parent_name)
            current = getattr(parent, leaf)
            if isinstance(current, LoRALinear):
                raise ValueError(f"LoRA already installed at layers.{index}.{target}")
            wrapper = LoRALinear(current, rank, alpha)
            setattr(parent, leaf, wrapper)
            modules[f"layers.{index}.{target}"] = wrapper
    if not modules:
        raise ValueError("LoRA targets matched no expert projections")
    return modules


def lora_parameters(modules):
    result = []
    for name, module in modules.items():
        result.append((f"{name}.lora_A", module.lora_A))
        result.append((f"{name}.lora_B", module.lora_B))
    return result


def lora_state_dict(modules):
    return {name: parameter.detach().cpu().clone() for name, parameter in lora_parameters(modules)}


def load_lora_state_dict(modules, state):
    expected = {name for name, _ in lora_parameters(modules)}
    if set(state) != expected:
        raise ValueError("LoRA overlay parameter set differs from installed adapters")
    parameters = dict(lora_parameters(modules))
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name].dtype))


def lora_parameter_count(modules):
    return sum(parameter.numel() for _, parameter in lora_parameters(modules))
