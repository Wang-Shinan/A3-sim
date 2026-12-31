"""Causal A3 force conditioning and bounded in-chunk action feedback."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn

from .policy import RekiA3Policy

HISTORY, FORCE_DIM, STATE_DIM, CHUNK = 4, 18, 8, 20
FORCE_FEATURE_DIM = HISTORY * (FORCE_DIM + 1)


class ForceFeatures(nn.Module):
    def __init__(self, center: Tensor, scale: Tensor):
        super().__init__()
        if center.shape != (FORCE_DIM,) or scale.shape != center.shape:
            raise ValueError("Expected 18 force-channel statistics")
        if not (torch.isfinite(center).all() and torch.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError("Invalid force-channel statistics")
        self.register_buffer("center", center.detach().to(torch.float32).clone())
        self.register_buffer("scale", scale.detach().to(torch.float32).clone())

    def forward(self, readings: Tensor) -> Tensor:
        if readings.shape[-2:] != (HISTORY, FORCE_DIM):
            raise ValueError("Expected four causal A3 force readings")
        readings = readings.to(self.center)
        valid = torch.isfinite(readings).all(-1, keepdim=True)
        x = ((readings - self.center) / self.scale).clamp(-8, 8)
        x = torch.where(valid, x, 0.0)
        return torch.cat([x, valid.to(x.dtype)], dim=-1).flatten(-2)


class TactileStateMLP(nn.Module):
    def __init__(self, proprio: nn.Module, hidden: int):
        super().__init__()
        self.proprio = proprio
        self.touch = nn.Sequential(nn.Linear(FORCE_FEATURE_DIM, 128), nn.GELU(), nn.Linear(128, hidden))
        nn.init.zeros_(self.touch[-1].weight)
        nn.init.zeros_(self.touch[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] not in (STATE_DIM, STATE_DIM + FORCE_FEATURE_DIM):
            raise ValueError("Invalid A3 state and force conditioning width")
        h = self.proprio(x[..., :STATE_DIM])
        if x.shape[-1] == STATE_DIM:
            return h
        features = x[..., STATE_DIM:].to(self.touch[0].weight)
        # No tactile modulation when the current force reading is missing.
        return h + (self.touch(features) * features[..., -1:]).to(h)


class ChunkFeedback(nn.Module):
    """Read normalized actions/state and causal force; output raw joint/gripper deltas."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * STATE_DIM + FORCE_FEATURE_DIM + 1, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, STATE_DIM),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("limit", torch.tensor([0.02] * 7 + [0.06]))

    def forward(self, nominal_norm: Tensor, state_norm: Tensor, force: Tensor, phase: Tensor) -> Tensor:
        x = torch.cat([nominal_norm, state_norm, force, phase], dim=-1).to(self.limit)
        return self.net(x).tanh() * self.limit


def apply_feedback(nominal: Tensor, delta: Tensor) -> Tensor:
    action = nominal + delta
    return torch.cat([action[..., :7], action[..., 7:].clamp(0, 1)], dim=-1)


def install_tactile_state(reki) -> TactileStateMLP:
    """Opt in to additional expert conditioning, leaving the original state MLP intact."""
    flow = reki.policy.model
    bank = flow.vlm_with_expert.state_mlps
    if reki.policy._compiled or reki.spec.state_dim != STATE_DIM or bank is None or flow.state_adaln_proj is None:
        raise ValueError("Force conditioning needs eager A3 with AdaLN")
    name = reki.spec.embodiment
    if name not in bank or isinstance(bank[name], TactileStateMLP):
        raise ValueError("Expected a native A3 state MLP to wrap once")
    proprio = bank[name]
    new_mlp = TactileStateMLP(proprio, flow.state_adaln_proj.in_features)
    new_mlp.touch.to(device=next(proprio.parameters()).device)
    bank[name] = new_mlp
    reki.reset()
    return new_mlp


def predict_with_force(reki, images, state, task: str, features: Tensor | None) -> np.ndarray:
    if features is None:
        return reki.predict(images=images, state=state, task=task)
    from reki.inference.features import EnvObs, build_inference_sample, decode_action, model_state
    from reki.inference.spec import select_stats
    from reki.policy.constants import OBS_STATE

    reki._check_inputs(images, state)
    spec = reki.spec
    state_stats, action_stats = select_stats(reki.stats, spec.per_task_stats, None)
    obs = EnvObs([Image.fromarray(images[k]) for k in spec.camera_keys], model_state(spec, state), task)
    batch = build_inference_sample(
        obs, preprocessor=reki.preprocessor, train_cfg=reki.train_cfg, state_stats=state_stats,
        embodiment=spec.embodiment, control_mode=spec.control_mode, device=reki.device,
        camera_indices=spec.camera_indices, robot_type=spec.robot_type, fps=spec.prompt_fps,
        action_dim=spec.action_dim, dataset=spec.dataset,
    )
    s = batch[OBS_STATE][0]
    batch[OBS_STATE] = [torch.cat([s, features.to(s)])]
    chunk = reki.policy.predict_action_chunk(batch)[0, :spec.n_action_steps, :spec.action_dim].float().cpu()
    return decode_action(chunk, action_stats, dataset=spec.dataset, euler_rot_dims=spec.euler_rot_dims).astype(np.float32)


class TactileA3Policy(RekiA3Policy):
    name = "dino_reki_tactile"

    def __init__(self, reki, features: ForceFeatures, feedback: ChunkFeedback | None, *, use_force: bool):
        super().__init__(predictor=reki)
        self.force_features = features.to(reki.device)
        self.feedback = feedback.to(reki.device).eval() if feedback is not None else None
        self.use_force = use_force
        self.force_history = deque(maxlen=HISTORY)
        self.latest: Tensor | None = None

    def reset(self, context=None):
        super().reset(context)
        self.force_history.clear()
        self.latest = None

    def _predict_chunk(self, images, state, task):
        return predict_with_force(self.model, images, state, task, self.latest if self.use_force else None)

    @torch.no_grad()
    def act(self, observation, task="transfer 10 cookies into target box"):
        value = observation.get("observation.force")
        reading = np.full(FORCE_DIM, np.nan, dtype=np.float32) if value is None else np.asarray(value, dtype=np.float32)
        if reading.shape != (FORCE_DIM,):
            raise ValueError("A3 force must have 18 channels")
        self.force_history.append(reading.copy())
        window = np.full((HISTORY, FORCE_DIM), np.nan, dtype=np.float32)
        window[-len(self.force_history):] = self.force_history
        self.latest = self.force_features(torch.from_numpy(window))
        nominal = super().act(observation, task)
        if self.feedback is None:
            return nominal
        return self._adjust(nominal, observation["observation.state"])

    def _adjust(self, nominal, state):
        from reki.data.robotics.normalization import normalize_feature
        from reki.inference.features import model_state, prep_eval_state
        from reki.inference.spec import select_stats

        reki = self.model
        spec = reki.spec
        state_stats, action_stats = select_stats(reki.stats, spec.per_task_stats, None)
        s = np.asarray(state, dtype=np.float32)[:STATE_DIM]
        if s.shape != (STATE_DIM,) or not np.isfinite(s).all():
            raise ValueError("Feedback requires a finite A3 joint state")
        action = torch.as_tensor(nominal[:STATE_DIM], dtype=torch.float32, device=reki.device)
        state_norm = prep_eval_state(torch.from_numpy(model_state(spec, s)), state_stats, dataset=spec.dataset).to(action)
        action_norm = normalize_feature(action, action_stats)
        phase = action.new_tensor([(CHUNK - 1 - len(self.queue)) / (CHUNK - 1)])
        force = self.latest if self.use_force else torch.zeros_like(self.latest)
        nominal[:STATE_DIM] = apply_feedback(action, self.feedback(action_norm, state_norm, force, phase)).cpu().numpy()
        return nominal
