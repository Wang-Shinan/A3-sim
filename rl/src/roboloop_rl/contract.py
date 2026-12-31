"""Lead-authored math for the bounded RL pilot; integration lives separately.

The experiment protocol owns hyperparameters. These functions deliberately do
not infer rewards from training losses or silently substitute terminal masks.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


def strict_success(info):
    return (
        bool(info["success"])
        and int(info["cookies_in_target"]) == 10
        and int(info["cookies_in_source"]) == 70
        and not bool(info.get("safety_reason"))
    )


def shaped_reward(previous_placed, next_placed, *, success, safety, terminal, config):
    """Potential-based shaping at one physical environment step.

    A task's 1600-step deadline is a terminal state. A collector/experiment
    budget cut before that deadline is not: bootstrap it but stop the GAE chain.
    The final absorbing state's potential is zero for success AND failure.
    """
    if success and safety:
        raise ValueError("Safety termination cannot also count as strict success")
    if (success or safety) and not terminal:
        raise ValueError("Success/safety must terminate the task")
    phi = float(np.clip(previous_placed, 0, 10)) / 10
    next_phi = 0.0 if terminal else float(np.clip(next_placed, 0, 10)) / 10
    if success:
        base = config["strict_success_bonus"]
    elif safety:
        base = config["safety_failure_penalty"]
    elif terminal:
        base = config.get("timeout_completion_bonus", 0.0) * float(
            np.clip(next_placed, 0, 10)
        ) / 10
    else:
        base = 0.0
    return float(
        base + config["potential_scale"] * (config["frame_discount"] * next_phi - phi)
    )


def discount_chunk(rewards, frame_discount):
    """Return discounted reward and discount for the actually executed actions."""
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 1 or not 1 <= len(rewards) <= 20 or not np.isfinite(rewards).all():
        raise ValueError("One decision must execute between 1 and 20 finite rewards")
    return float(np.dot(frame_discount ** np.arange(len(rewards)), rewards)), (
        float(frame_discount ** len(rewards))
    )


def gae(rewards, discounts, values, next_values, terminals, chain_continues, lam):
    """GAE over ordered decisions, never propagating across resets/buffer cuts.

    next_values[i] is V of that transition's real successor, never the reset
    observation. chain_continues[i] is false at ANY episode/rollout boundary.
    """
    arrays = [np.asarray(x) for x in (
        rewards, discounts, values, next_values, terminals, chain_continues
    )]
    r, d, v, nv, terminal, chain = arrays
    if not arrays or any(x.ndim != 1 or x.shape != r.shape for x in arrays):
        raise ValueError("GAE inputs must be matching vectors")
    if not all(np.isfinite(x).all() for x in (r, d, v, nv)):
        raise ValueError("Nonfinite GAE input")
    if np.any(np.asarray(terminal, bool) & np.asarray(chain, bool)):
        raise ValueError("A terminal transition cannot continue an advantage chain")
    advantage = np.zeros(len(r), dtype=np.float64)
    carry = 0.0
    for i in range(len(r) - 1, -1, -1):
        delta = r[i] + d[i] * (not bool(terminal[i])) * nv[i] - v[i]
        carry = delta + d[i] * lam * bool(chain[i]) * carry
        advantage[i] = carry
    return advantage.astype(np.float32), (advantage + v).astype(np.float32)


def normalized_advantages(advantage):
    return (advantage - advantage.mean()) / (
        advantage.std(unbiased=False).clamp_min(1e-8)
    )


def tanh_normal_log_prob(pre_tanh, mean, log_std):
    """Density in unit tanh-residual coordinates, not physical joint units."""
    log_base = -0.5 * (
        ((pre_tanh - mean) * torch.exp(-log_std)).square()
        + 2 * log_std + math.log(2 * math.pi)
    )
    log_jacobian = 2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))
    return (log_base - log_jacobian).sum(dim=-1)


def clipped_actor_loss(ratio, advantage, clip):
    if ratio.shape != advantage.shape:
        raise ValueError("Ratio and advantage must both be [batch]")
    return -torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
    ).mean()


def ppo_actor_loss(new_log_prob, old_log_prob, advantage, clip):
    ratio = torch.exp(new_log_prob - old_log_prob.detach())
    return clipped_actor_loss(ratio, advantage.detach(), clip), ratio


def fpo_actor_loss(new_cfm, old_cfm, advantage, clip, difference_clip=3.0):
    """FPO CFM surrogate, NOT an exact action-likelihood ratio.

    Matches the mean-of-fixed-draw loss-difference construction in
    akanazawa/fpo@418c2554f7cd22d52e14c07d951280929d73bf2f,
    gridworld/models/fpo.py:197-220. Noise, time, action and conditioning
    are the same in old/new losses. Both losses have shape [batch, draws].
    """
    if new_cfm.ndim != 2 or new_cfm.shape != old_cfm.shape:
        raise ValueError("CFM losses must be matching [batch, draws] tensors")
    difference = (old_cfm.detach() - new_cfm).clamp(-difference_clip, difference_clip)
    ratio = torch.exp(difference.mean(dim=-1).clamp(-difference_clip, difference_clip))
    return clipped_actor_loss(ratio, advantage.detach(), clip), ratio


def sac_target(reward, discount, terminal, next_q1, next_q2, next_log_prob, alpha):
    """All tensors are [batch]; genuine task terminals have zero bootstrap."""
    shape = reward.shape
    if reward.ndim != 1 or any(
        x.shape != shape for x in (discount, terminal, next_q1, next_q2, next_log_prob)
    ):
        raise ValueError("SAC targets require matching [batch] tensors")
    return (
        reward + discount * (~terminal.bool()).to(reward.dtype)
        * (torch.minimum(next_q1, next_q2) - alpha * next_log_prob)
    ).detach()


def sac_actor_loss(q1, q2, log_prob, alpha):
    return (alpha.detach() * log_prob - torch.minimum(q1, q2)).mean()


def sac_temperature_loss(log_alpha, log_prob, target_entropy):
    return -(log_alpha * (log_prob.detach() + target_entropy)).mean()


def residual_action(base_chunk, unit_residual, bounds):
    """One bounded correction per decision, left arm only; no right-arm changes."""
    base_chunk = np.asarray(base_chunk, dtype=np.float64)
    unit_residual = np.asarray(unit_residual, dtype=np.float64)
    bounds = np.asarray(bounds, dtype=np.float64)
    if base_chunk.shape != (20, 8) or unit_residual.shape != (8,) or bounds.shape != (8,):
        raise ValueError("Expected base[20,8], unit residual[8], bounds[8]")
    if not all(np.isfinite(x).all() for x in (base_chunk, unit_residual, bounds)):
        raise ValueError("Nonfinite residual action")
    if np.any(np.abs(unit_residual) > 1 + 1e-7) or np.any(bounds <= 0):
        raise ValueError("Residual outside its declared action space")
    return base_chunk + unit_residual[None, :] * bounds[None, :]


def reki_cfm_losses(flow_model, context, register_snapshot, state, action, noise, times, n):
    """Differentiate current REKI velocity with fixed behavior recurrent context.

    This is a stop-gradient recurrent-context FPO adaptation. Previous register
    k/v are captured BEFORE sampling the action; they are not recomputed with
    new weights and do not receive gradients. Current-frame expert projections,
    registers, state projections and velocity DO receive gradients.

    context: detached frozen-VLM ca_src, ca_src_pos, ca_cu, ca_start.
    register_snapshot: detached k, v, n_valid plus integer capacity.
    state: normalized [8] proprioception before the trainable state MLP.
    action: un-clipped normalized native sample [1,20,32], NOT executed/clipped targets.
    noise: [draws,20,32] with padded dimensions zero; times: [draws].
    n: actually executed chunk length (1..20); real action dimensions are 0..7.
    """
    from reki.vlm.qwen3_5.inference import CrossAttnCache

    if action.shape != (1, 20, 32) or noise.shape[1:] != (20, 32):
        raise ValueError("Unexpected native latent action/noise shape")
    if times.shape != (noise.shape[0],) or not 1 <= n <= 20:
        raise ValueError("Invalid CFM draws or executed chunk length")
    if torch.any(action[..., 8:] != 0) or torch.any(noise[..., 8:] != 0):
        raise ValueError("Padded action dimensions must stay zero")
    if torch.any((times < 0) | (times > 1)):
        raise ValueError("CFM times must be in [0,1]")
    # Inference caches pad CA storage; varlen backward requires valid K/V rows.
    cu = context["ca_cu"]
    if cu.numel() != 2 or int(cu[0]) != 0:
        raise ValueError("Expected one cross-attention source segment")
    valid = int(cu[-1])
    source = context["ca_src"]
    positions = context["ca_src_pos"]
    if not 0 < valid <= source.shape[0] or positions.shape[-1] != source.shape[0]:
        raise ValueError("Invalid cross-attention source length")
    context = dict(context)
    context["ca_src"] = source[:valid]
    context["ca_src_pos"] = positions[..., :valid]
    device = action.device
    vwe = flow_model.vlm_with_expert
    losses = []
    # Fresh cache per draw: never reuse projected expert K/V across parameter updates.
    for j in range(noise.shape[0]):
        past = CrossAttnCache()
        for name in ("ca_src", "ca_src_pos", "ca_cu", "ca_start"):
            setattr(past, name, context[name].detach().to(device))
        reg = SimpleNamespace(
            k=register_snapshot["k"].detach().to(device),
            v=register_snapshot["v"].detach().to(device),
            n_valid=register_snapshot["n_valid"].detach().to(device),
            capacity=int(register_snapshot["capacity"]),
        )
        t = times[j:j + 1].detach().float()
        eps = noise[j:j + 1].detach()
        target_action = action.detach()
        x_t = t.reshape(1, 1, 1) * eps + (1 - t.reshape(1, 1, 1)) * target_action
        with torch.autocast(device_type=device.type, enabled=False):
            cond = flow_model._time_mlp(flow_model._time_sinusoid(t))
        cond = cond + flow_model._state_adaln_cond(["a3_left_joint"], [state.detach()])
        mods = vwe.expert_modulations(cond.to(flow_model.dtype))
        vwe.register_prepare(past, reg, 20)
        out, _, _, _ = vwe.denoise_first_step_register(
            flow_model._action_embs(x_t), past, vwe.split_modulation(mods), reg.k, reg.v
        )
        velocity = flow_model._velocity(out, 1, 20).float()
        target = eps.float() - target_action.float()
        losses.append((velocity[:, :n, :8] - target[:, :n, :8]).square().mean())
    return torch.stack(losses)
