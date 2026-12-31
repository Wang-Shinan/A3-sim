"""Adapters around the inspected, unmodified native REKI inference implementation.

Sampling uses normal detached tensors and a private CUDA RNG stream. The only
canonicalization of the captured latent is zeroing its unused padding; the eight
real dimensions are exactly the native sample, before decode/clamping.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from roboloop.common import sha256, use_vendor, write_json
from roboloop_rl.contract import fpo_actor_loss, reki_cfm_losses


def _clone(value):
    """Persist ordinary detached tensors, even if a caller enabled inference mode."""
    with torch.inference_mode(False):
        return value.detach().clone()


def _tensor_hash(named_tensors):
    digest = hashlib.sha256()
    for name, tensor in named_tensors:
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
        for part in raw.split(16 * 1024 * 1024):
            digest.update(part.cpu().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_source(config):
    if config.get("checkpoint_format") != "parallel20k":
        from roboloop.artifacts import runtime_checkpoint
        return runtime_checkpoint(config["base_checkpoint"])
    path = Path(config["base_checkpoint"]).resolve()
    for name in ("model.safetensors", "train_config.yaml", "reki_inference.json",
                 "reki_stats.safetensors", "training_state.json"):
        if not (path / name).is_file():
            raise ValueError(f"Incomplete parallel20k checkpoint: {path / name}")
    spec = json.loads((path / "reki_inference.json").read_text())
    if (spec["dataset"] not in ("public100", "multitask")
            or (spec["state_dim"], spec["action_dim"]) != (8, 8)
            or spec["embodiment"] != "a3_left_joint"
            or spec["control_mode"] != "absolute joint"
            or spec["prompt_fps"] != 20 or spec["n_action_steps"] != 20
            or spec["chunk_size"] != 20
            or spec["camera_keys"] != ["camera_top", "camera_wrist_left", "camera_wrist_right"]):
        raise ValueError("Parallel20k checkpoint does not match the A3 8D/20Hz contract")
    step = json.loads((path / "training_state.json").read_text())["step"]
    if step != 20000:
        raise ValueError("Parallel20k initialization requires the selected 20000-step checkpoint")
    receipt = dict(sha256=sha256(path / "model.safetensors"), step=step)
    if receipt["sha256"] != config["base_weight_sha256"]:
        raise ValueError("Pristine base checkpoint hash differs from protocol")
    return path, receipt


def verify_renderer(env):
    """Read the actual live camera GL context after the environment's reset."""
    from roboloop_rl.runtime.process_env import ProcessEnv
    if isinstance(env, ProcessEnv):
        # The live context lives in the environment worker process; the proxy
        # forwards to its real-env verification plus leased-GPU evidence.
        return env.verify_renderer()
    from OpenGL import GL

    renderer = getattr(env, "_renderer", None)
    if renderer is None:
        raise RuntimeError("Renderer verification requires a camera-rendered reset observation")
    renderer._gl_context.make_current()
    identity = {}
    for name, enum in (
        ("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER), ("version", GL.GL_VERSION),
    ):
        value = GL.glGetString(enum)
        if value is None:
            raise RuntimeError(f"Live GL context has no {name} string")
        identity[name] = value.decode()
    if "NVIDIA" not in identity["vendor"] or "H20" not in identity["renderer"]:
        raise RuntimeError(f"Registered experiment requires NVIDIA H20 EGL, got {identity}")
    guard = getattr(env, "_egl_guard", None)
    identity["nvidia_egl_context_refresh"] = guard is not None
    identity["rgb_write_guard"] = guard is not None
    if identity["version"].split()[-1:] == ["535.216.01"] and guard is None:
        raise RuntimeError("H20/535 requires the verified EGL context-refresh and RGB-write guard")
    return identity


class NativeAdapter:
    """One independently loaded base/expert and register cache per worker."""

    def __init__(self, config, arm, device="cuda:0"):
        from roboloop.data import register_a3

        use_vendor()
        register_a3()
        from reki import RekiPolicy

        self.config = config
        self.arm = arm
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Native REKI requires CUDA")
        self.runtime_path, self.receipt = checkpoint_source(config)
        if self.receipt["sha256"] != config["base_weight_sha256"]:
            raise ValueError("Pristine base checkpoint hash differs from protocol")
        if config.get("checkpoint_format") == "parallel20k":
            from reki.data.robotics.registry import DATASETS
            dataset = json.loads((self.runtime_path / "reki_inference.json").read_text())["dataset"]
            DATASETS[dataset] = DATASETS["a3"]
        self.native = RekiPolicy.from_pretrained(
            self.runtime_path, device=str(self.device), use_ema=False, compile=False,
        )
        self.model = self.native.policy
        if config.get("checkpoint_format") == "parallel20k":
            from safetensors import safe_open
            expected = self.model.state_dict()
            with safe_open(self.runtime_path / "model.safetensors", framework="pt", device="cpu") as weights:
                keys = set(weights.keys())
                missing = set(expected) - keys
                embed = "model.vlm_with_expert.vlm.model.language_model.embed_tokens.weight"
                head = "model.vlm_with_expert.vlm.lm_head.weight"
                if head in keys:
                    missing.discard(embed)
                if missing or keys - set(expected):
                    raise ValueError(f"Inexact REKI checkpoint keys: {missing=}, extra={keys - set(expected)}")
                for key in keys:
                    if tuple(weights.get_slice(key).get_shape()) != tuple(expected[key].shape):
                        raise ValueError(f"REKI checkpoint shape mismatch: {key}")
        self.flow_model = self.model.model
        self.right_hold = None
        self.queue = []
        self.noise_seed = None
        self.calls = 0
        self.native_rng = torch.Generator(device=self.device)
        self.native_rng.manual_seed(config["learner_seeds"][0])
        cfg, spec = self.model.config, self.native.spec
        if (
            spec.action_dim != 8 or spec.state_dim != 8 or spec.n_action_steps != 20
            or spec.prompt_fps != 20 or cfg.chunk_size != 20
            or cfg.max_action_dim != 32 or cfg.num_inference_steps != 10
            or cfg.history_k != 3 or cfg.state_encoding != "adaln"
            or spec.embodiment != "a3_left_joint"
        ):
            raise ValueError("Native REKI identity/cadence does not match the frozen protocol")
        if not self.native.train_cfg.train_expert_only:
            raise ValueError("Base configuration must retain the native expert-only freeze")
        # Preserve the native expert-only parameter set before freezing residual arms.
        self.expert_names = tuple(n for n, p in self.model.named_parameters() if p.requires_grad)
        expert_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if expert_count != config["fpo"]["expected_trainable_parameters"]:
            raise ValueError(f"Native expert parameter count {expert_count} differs from protocol")
        if arm != "fpo":
            self.model.requires_grad_(False)
        self.lora_modules = {}
        self.lora_spec = config.get("lora")
        if self.lora_spec is not None:
            if arm == "fpo":
                raise ValueError("The FPO arm trains the full expert; LoRA is a separate arm")
            from roboloop_rl.lora import install_lora
            self.lora_modules = install_lora(
                self.flow_model, rank=int(self.lora_spec["rank"]),
                alpha=float(self.lora_spec["alpha"]),
                targets=tuple(self.lora_spec["targets"]))
        self.model.eval()
        self._ensure_register_cache()
        processor = Path(self.native.train_cfg.vlm_model_id)
        if not processor.is_dir():
            raise ValueError("Registered native processor must resolve to verified local assets")
        processor_files = {
            str(p.relative_to(processor)): sha256(p)
            for p in sorted(processor.rglob("*")) if p.is_file()
        }
        self.identity = dict(
            base_weight_sha256=self.receipt["sha256"],
            model="native_REKI_Qwen3.5_expert", processor=str(self.native.train_cfg.vlm_model_id),
            processor_files_sha256=processor_files,
            train_config_sha256=sha256(self.runtime_path / "train_config.yaml"),
            normalization_sha256=sha256(self.runtime_path / "reki_stats.safetensors"),
            inference_spec_sha256=sha256(self.runtime_path / "reki_inference.json"),
            expert_parameters=expert_count, action_dimensions=8, latent_dimensions=32,
            chunk_length=20, inference_euler_steps=10, history_k=3,
        )

    def _ensure_register_cache(self):
        if self.model._register_cache is None:
            from reki.vlm.common import RegisterCache

            vwe = self.flow_model.vlm_with_expert
            attn = vwe.expert_layer(0).self_attn
            with torch.inference_mode(False):
                self.model._register_cache = RegisterCache(
                    len(vwe.action_expert.layers), self.model.config.action_expert_num_registers,
                    max(0, self.model.config.history_k - 1), attn.n_kv_heads, attn.head_dim,
                    attn.k_proj.weight.dtype, attn.k_proj.weight.device,
                )
        return self.model._register_cache

    def bind_env(self, env):
        targets = np.asarray(env.current_joint_action, dtype=np.float64)
        if targets.shape != (16,) or not np.isfinite(targets).all():
            raise ValueError("Expected real 16D reset hold targets")
        self.right_hold = targets[8:].copy()

    def reset(self, noise_seed=None, *, policy_noise_seed=None):
        if noise_seed is None:
            noise_seed = policy_noise_seed
        if noise_seed is None:
            raise ValueError("Every episode requires its independent native sampling seed")
        self.native.reset()
        self.queue.clear()
        self.noise_seed = int(noise_seed)
        self.native_rng.manual_seed(self.noise_seed)
        self.calls = 0

    def _batch(self, observation, task):
        from PIL import Image
        from reki.inference.features import EnvObs, build_inference_sample, model_state
        from reki.inference.spec import select_stats

        state = np.asarray(observation["observation.state"], dtype=np.float32)[:8].copy()
        images = {
            dst: np.asarray(observation[f"observation.images.{src}"])
            for src, dst in zip(
                ("front", "left_wrist", "right_wrist"),
                ("camera_top", "camera_wrist_left", "camera_wrist_right"), strict=True,
            )
        }
        self.native._check_inputs(images, state)
        state_stats, action_stats = select_stats(self.native.stats, self.native.spec.per_task_stats, None)
        obs = EnvObs(
            images=[Image.fromarray(images[k]) for k in self.native.spec.camera_keys],
            state_raw=model_state(self.native.spec, state), task_text=task,
        )
        spec = self.native.spec
        batch = build_inference_sample(
            obs, preprocessor=self.native.preprocessor, train_cfg=self.native.train_cfg,
            state_stats=state_stats, embodiment=spec.embodiment, control_mode=spec.control_mode,
            device=str(self.device), action_dim=8, dataset=spec.dataset,
            camera_indices=spec.camera_indices, robot_type=spec.robot_type, fps=spec.prompt_fps,
        )
        return batch, action_stats

    def sample(self, observation, remaining_time, task="transfer 10 cookies into target box"):
        from reki.inference.features import decode_action
        from reki.policy.constants import OBS_LANGUAGE_TOKENS, OBS_STATE

        if self.noise_seed is None:
            raise RuntimeError("Reset the independent native RNG before sampling")
        if not 0 <= float(remaining_time) <= 1:
            raise ValueError("Remaining time must be the registered fraction of 1600 steps")
        # Persisted contexts must never be inference tensors: new CFM forwards need autograd.
        with torch.inference_mode(False), torch.no_grad():
            batch, action_stats = self._batch(observation, task)
            tokens = batch[OBS_LANGUAGE_TOKENS]
            if tokens.ndim == 1:
                tokens = tokens.unsqueeze(0)
            register = self._ensure_register_cache()
            snapshot = {name: _clone(getattr(register, name)) for name in ("k", "v", "n_valid")}
            snapshot["capacity"] = int(register.capacity)
            state = _clone(batch[OBS_STATE][0])
            # Run the unchanged native noise function while isolating its global RNG use.
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            with torch.random.fork_rng(devices=[index]):
                torch.cuda.set_rng_state(self.native_rng.get_state(), self.device)
                noise = self.flow_model.sample_noise((1, 20, 32), self.device)
                self.native_rng.set_state(torch.cuda.get_rng_state(self.device))
            noise = self.flow_model._zero_pad_dims(noise, 8)
            past = self.flow_model._prefill(batch["vision_inputs"], tokens)
            vwe = self.flow_model.vlm_with_expert
            vwe.gather_cross_attn_source(past, self.flow_model.ca_source_bucket)
            context = {name: _clone(getattr(past, name)) for name in (
                "ca_src", "ca_src_pos", "ca_cu", "ca_start",
            )}
            real_rows = int(past.ca_cu[-1].item())
            if not 1 <= real_rows <= past.ca_src.shape[0] or past.ca_src.shape[-1] != 2048:
                raise ValueError("Native frozen VLM feature dimension/source rows differ")
            pooled = past.ca_src[:real_rows].mean(0)
            pooled = F.layer_norm(pooled.float(), (2048,), eps=1e-5)
            state_cond = self.flow_model._state_adaln_cond(batch["state_mlp_embodiment"], [state])
            latent, current_k, current_v = self.flow_model._expert_actions(
                noise, past, register, state_cond, 8, 10,
            )
            register.append_frame(current_k, current_v)
            # Native decode discards padding. Canonical padding is required by the CFM contract.
            action = _clone(self.flow_model._zero_pad_dims(latent, 8))
            normalized = action[0, :, :8].float().clamp(-1, 1)
            rot = self.native.spec.euler_rot_dims
            physical = decode_action(
                action[0, :, :8].float().cpu(), action_stats, dataset=self.native.spec.dataset,
                euler_rot_dims=tuple(rot) if rot is not None else None,
            ).astype(np.float32)
            remaining = torch.tensor([remaining_time], dtype=torch.float32, device=self.device)
            features = torch.cat([pooled, state.float(), normalized.reshape(-1), remaining]).detach()
            value_features = torch.cat([pooled, state.float(), remaining]).detach()
            if features.shape != (2217,) or value_features.shape != (2057,):
                raise ValueError("Registered actor/value feature dimensions differ")
            if physical.shape != (20, 8) or not np.isfinite(physical).all():
                raise ValueError("Native requested actions are not finite 20x8")
            self.calls += 1
            return dict(
                base_chunk=physical, features=features, value_features=value_features,
                payload=dict(
                    context=context, register_snapshot=snapshot, state=state, action=action,
                    noise=_clone(noise), policy_noise_seed=self.noise_seed,
                    native_decision_index=self.calls - 1,
                    latent_padding_canonicalized_with_native_zero_pad=True,
                ),
            )

    def predict(self, observation, task, env_steps):
        return self.sample(observation, (1600 - env_steps) / 1600, task)

    def lora_parameters(self):
        from roboloop_rl.lora import lora_parameters
        return lora_parameters(self.lora_modules)

    def lora_state_dict(self):
        from roboloop_rl.lora import lora_state_dict
        return lora_state_dict(self.lora_modules)

    def load_lora_state_dict(self, state):
        from roboloop_rl.lora import load_lora_state_dict
        return load_lora_state_dict(self.lora_modules, state)

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def make_optimizer(self):
        from reki.policy.optim import StochasticRoundingAdamW

        if self.arm != "fpo":
            raise ValueError("Only FPO owns a native expert optimizer")
        cfg = self.config["fpo"]
        return StochasticRoundingAdamW(
            self.trainable_parameters(), lr=cfg["actor_lr"], betas=tuple(cfg["actor_betas"]),
            weight_decay=cfg["actor_weight_decay"], master_weights=True,
        )

    def frozen_parameter_hash(self):
        return _tensor_hash((n, p) for n, p in self.model.named_parameters() if not p.requires_grad)

    def expert_parameter_hash(self):
        names = set(self.expert_names)
        return _tensor_hash((n, p) for n, p in self.model.named_parameters() if n in names)

    def expert_state_dict(self):
        names = set(self.expert_names)
        return {n: _clone(p).cpu() for n, p in self.model.named_parameters() if n in names}

    def load_expert_state_dict(self, state):
        if set(state) != set(self.expert_names):
            raise ValueError("Expert checkpoint parameter set differs from native expert-only set")
        current = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, value in state.items():
                current[name].copy_(value.to(current[name]))
        self.model.eval()

    def state_dict(self):
        """Sampling RNG and recurrent context, independent of learner optimizer state."""
        register = self._ensure_register_cache()
        return dict(
            noise_seed=self.noise_seed, calls=self.calls, native_rng=self.native_rng.get_state(),
            register={n: _clone(getattr(register, n)).cpu() for n in ("k", "v", "n_valid")},
            register_n_frames=register.n_frames, base_weight_sha256=self.receipt["sha256"],
            right_hold=self.right_hold, native_identity=self.identity,
        )

    def load_state_dict(self, state):
        if state["base_weight_sha256"] != self.receipt["sha256"]:
            raise ValueError("Sampling state references a different pristine base")
        if state["native_identity"] != self.identity:
            raise ValueError("Sampling state references changed model/processor/normalization assets")
        self.native_rng.set_state(state["native_rng"].cpu())
        self.noise_seed, self.calls = state["noise_seed"], state["calls"]
        register = self._ensure_register_cache()
        for name, value in state["register"].items():
            getattr(register, name).copy_(value.to(getattr(register, name)))
        register.n_frames = int(state["register_n_frames"])
        self.right_hold = state["right_hold"]
        self.queue.clear()

    def export_bundle(self, path, *, counters=None):
        """Deployable base identity plus actual expert overlay and native spec/stats."""
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        for name in ("train_config.yaml", "reki_inference.json", "reki_stats.safetensors", "config.json"):
            source = self.runtime_path / name
            if source.is_file():
                shutil.copy2(source, path / name)
        if self.arm == "fpo":
            save_file(self.expert_state_dict(), str(path / "expert.safetensors"))
        if self.lora_modules:
            save_file(self.lora_state_dict(), str(path / "lora.safetensors"))
            write_json(path / "lora.json", dict(
                format="reki_expert_lora_v1", rank=int(self.lora_spec["rank"]),
                alpha=float(self.lora_spec["alpha"]), targets=list(self.lora_spec["targets"])))
        manifest = dict(
            format="native_REKI_base_plus_expert_overlay_v1", arm=self.arm,
            base_checkpoint=str(Path(self.config["base_checkpoint"]).resolve()),
            base_weight_sha256=self.receipt["sha256"], identity=self.identity, counters=counters or {},
            files={p.name: sha256(p) for p in sorted(path.iterdir()) if p.is_file()},
        )
        identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        write_json(path / "bundle.json", dict(manifest, policy_sha256=identity))
        return identity

    def load_bundle(self, path):
        from safetensors.torch import load_file

        path = Path(path)
        manifest = json.loads((path / "bundle.json").read_text())
        identity = manifest.pop("policy_sha256")
        if hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() != identity:
            raise ValueError("Policy bundle identity mismatch")
        if manifest["base_weight_sha256"] != self.receipt["sha256"]:
            raise ValueError("Policy bundle base identity mismatch")
        if manifest["identity"] != self.identity:
            raise ValueError("Policy bundle processor/model/normalization identity mismatch")
        present = {p.name for p in path.iterdir() if p.is_file() and p.name != "bundle.json"}
        if present != set(manifest["files"]):
            raise ValueError("Policy bundle file membership mismatch")
        for name, expected in manifest["files"].items():
            if sha256(path / name) != expected:
                raise ValueError(f"Policy bundle artifact hash mismatch: {name}")
        if (path / "expert.safetensors").is_file():
            self.load_expert_state_dict(load_file(str(path / "expert.safetensors")))
        if (path / "lora.safetensors").is_file():
            if not self.lora_modules:
                raise ValueError("Policy bundle carries a LoRA overlay this arm cannot host")
            spec = json.loads((path / "lora.json").read_text())
            if (spec["rank"], spec["alpha"], tuple(spec["targets"])) != (
                    int(self.lora_spec["rank"]), float(self.lora_spec["alpha"]),
                    tuple(self.lora_spec["targets"])):
                raise ValueError("Policy bundle LoRA spec differs from the registered protocol")
            self.load_lora_state_dict(load_file(str(path / "lora.safetensors")))
        return identity


def fpo_native_gate(adapter, decision, required=("expert", "state", "frozen_clean")):
    """Native velocity equivalence, ratio identity, immutable history, true gradients.

    required names the gradient groups that must receive nonzero finite
    gradients: the full-expert FPO arm expects expert/state/frozen_clean; the
    LoRA arm expects lora/frozen_clean since base expert and state projections
    stay frozen.

    The captured velocity is obtained by observing the supplied CFM helper's own
    forward, so this gate cannot silently validate a second CFM implementation.
    """
    from reki.vlm.qwen3_5.inference import CrossAttnCache

    payload = dict(decision.get("payload", decision))
    # Collector records preserve the actual sampling noise separately from CFM draws.
    native_noise = payload.get("native_noise", payload.get("noise"))
    if native_noise is None or tuple(native_noise.shape) != (1, 20, 32):
        raise ValueError("Native velocity gate requires actual sampled [1,20,32] action noise")
    for name in ("state", "action"):
        payload[name] = payload[name].detach().to(adapter.device)
    native_noise = native_noise.detach().to(adapter.device)
    for name in ("context", "register_snapshot"):
        payload[name] = {
            key: value.detach().to(adapter.device) if isinstance(value, torch.Tensor) else value
            for key, value in payload[name].items()
        }
    n = int(payload.get("n", 20))
    flow = adapter.flow_model
    context, register = payload["context"], payload["register_snapshot"]
    saved_hash = _tensor_hash((n, register[n]) for n in ("k", "v", "n_valid"))
    past = CrossAttnCache()
    for name, value in context.items():
        setattr(past, name, value.detach())
    reg = SimpleNamespace(**register)
    with torch.no_grad():
        state_cond = flow._state_adaln_cond(["a3_left_joint"], [payload["state"]])
        mods, dt = flow._step_modulations(10, state_cond)
        first, _, _ = flow._expert_first_step(native_noise, past, reg, mods[:1], dt, 8)
        native_velocity = (first - native_noise) / dt
    captured = []
    original_velocity = flow._velocity

    def observe_velocity(*args, **kwargs):
        result = original_velocity(*args, **kwargs)
        captured.append(result)
        return result

    times = torch.ones(1, dtype=torch.float32, device=adapter.device)
    noise = native_noise
    adapter.model.zero_grad(set_to_none=True)
    flow._velocity = observe_velocity
    try:
        with torch.enable_grad():
            new = reki_cfm_losses(
                flow, context, register, payload["state"], payload["action"], noise, times, n,
            )
            if len(captured) != 1:
                raise RuntimeError("CFM velocity gate did not observe exactly one native forward")
            torch.testing.assert_close(
                captured[0].float(), native_velocity.float(), rtol=0.02, atol=0.02,
            )
            if not new.requires_grad:
                raise RuntimeError("CFM new loss has no autograd graph")
            new.sum().backward()
    finally:
        flow._velocity = original_velocity
    with torch.no_grad():
        old = reki_cfm_losses(
            flow, context, register, payload["state"], payload["action"], noise, times, n,
        )
        _, ratio = fpo_actor_loss(new.detach()[None], old[None], torch.ones(1, device=adapter.device), 0.2)
        torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=0, atol=1e-6)
    if saved_hash != _tensor_hash((n, register[n]) for n in ("k", "v", "n_valid")):
        raise RuntimeError("Saved behavior register was mutated by CFM forwards")
    finite = True
    groups = dict(expert=False, state=False, lora=False, frozen_clean=True)
    for name, parameter in adapter.model.named_parameters():
        grad = parameter.grad
        if grad is not None:
            finite &= bool(torch.isfinite(grad).all().item())
            nonzero = bool(torch.any(grad != 0).item())
            if "action_expert" in name:
                groups["expert"] |= nonzero
            if "state_" in name:
                groups["state"] |= nonzero
            if "lora_" in name:
                groups["lora"] |= nonzero
            if not parameter.requires_grad:
                groups["frozen_clean"] = False
    adapter.model.zero_grad(set_to_none=True)
    if not finite or not all(groups[name] for name in required):
        raise RuntimeError(f"FPO gradient gate failed: finite={finite}, groups={groups}")
    return dict(
        ratio_identity=float(ratio.item()), velocity_agrees=True,
        velocity_max_absolute_error=float((captured[0].detach() - native_velocity).abs().max().item()),
        register_unchanged=True, finite_gradients=finite, **groups,
    )
