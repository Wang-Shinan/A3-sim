"""Integration checks for collection boundaries, capture isolation and restoration."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from roboloop_rl.contract import gae
from roboloop_rl.runtime.collector import SynchronousCollector, verify_capture
from test_rl_learners import (  # noqa: F401
    test_fpo_adapter_checkpoint_restores_native_optimizer_fixed_draws_rng_and_update,
    test_ppo_checkpoint_restores_optimizer_rollout_and_rng_then_updates,
    test_sac_checkpoint_restores_targets_temperature_replay_optimizer_and_rng,
)

from roboloop.common import ROOT, load_yaml, read_json


def _obs(value):
    result = {"observation.state": np.full(16, value, dtype=np.float32)}
    result.update({f"observation.images.{camera}": np.full((256, 256, 3), value % 256, np.uint8)
                   for camera in ("front", "left_wrist", "right_wrist")})
    return result


class FakeEnv:
    def __init__(self, task_steps=100):
        self.task_steps = task_steps
        self.current_joint_action = np.r_[np.zeros(8), np.arange(8) + 10.0]
        self.data = SimpleNamespace(time=0.0)
        self.actions = []

    def reset(self, *, seed, options):
        self.seed, self.steps = seed, 0
        self.actions = []
        self.randomization_metadata = dict(seed=seed, options=options)
        return _obs(seed), self._info()

    def _info(self, action=None):
        return dict(success=False, cookies_in_target=self.steps, cookies_in_source=80 - self.steps,
                    safety_reason=None, success_hold_count=0,
                    applied_action=np.zeros(16) if action is None else np.asarray(action) * 0.9)

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        self.steps += 1
        self.data.time = self.steps / 20
        return _obs(self.seed + self.steps), 100 + self.steps, False, self.steps == self.task_steps, self._info(action)


class FakeNative:
    def __init__(self):
        self.calls = 0
        self.resets = []

    def bind_env(self, env):
        self.right_hold = env.current_joint_action[8:].copy()

    def reset(self, seed):
        self.resets.append(seed)

    def sample(self, observation, remaining_time, task=None):
        self.calls += 1
        state = observation["observation.state"]
        # Every action and every environment is distinguishable.
        base = np.arange(160, dtype=np.float64).reshape(20, 8) / 100 + state[0]
        return dict(base_chunk=base, features=np.full(2217, state[0], dtype=np.float32),
                    value_features=np.full(2057, state[0], dtype=np.float32),
                    payload=dict(action=torch.zeros(1, 20, 32), noise=torch.zeros(1, 20, 32)))


def _collector(tmp_path, name="one", task_steps=100, *, deadline=1600):
    config = load_yaml(ROOT / "rl/configs/baselines_v1.yaml")
    config["task"]["episode_max_env_steps"] = deadline
    config["reward"]["frame_discount"] = 0.9
    metadata = dict(run_id="integration", algorithm="sac", split="smoke", policy_version="test0",
                    base_weight_sha256="base", protocol_sha256="protocol", task_instruction="task")
    env, native = FakeEnv(task_steps), FakeNative()
    return SynchronousCollector(env, native, None, config, tmp_path / name / "trajectories",
                                tmp_path / name / "decisions", metadata)


def test_zero_residual_distinct_actions_right_hold_single_call_and_reset(tmp_path):
    collector = _collector(tmp_path, task_steps=20)
    collector.reset(3, 100, options={"appearance_seed": 3})
    transition = collector.step(100)
    expected = np.arange(160, dtype=float).reshape(20, 8) / 100 + 3
    np.testing.assert_array_equal(np.stack(collector.env.actions)[:, :8], expected)
    np.testing.assert_array_equal(np.stack(collector.env.actions)[:, 8:], np.tile(np.arange(8) + 10, (20, 1)))
    assert collector.native.calls == 1 and transition["n"] == 20 and transition["terminal"]
    assert transition["action"].shape == (8,) and transition["native_action"].shape == (1, 20, 32)
    assert collector.total_env_steps == 20
    collector.reset(7, 101, options={"appearance_seed": 7})
    assert collector.cached is None and collector.decision_index == 0
    assert collector.native.resets == [100, 101]
    collector.step(1)
    np.testing.assert_array_equal(collector.env.actions[0][:8], np.arange(8) / 100 + 7)
    assert collector.total_env_steps == 21


def test_task_cutoff_and_collection_cutoff_real_successor_discount_and_gae(tmp_path):
    terminal = _collector(tmp_path, "terminal", deadline=3)
    terminal.reset(11, 100, options={})
    task_transition = terminal.step(100)
    assert task_transition["terminal"] and not task_transition["collector_cut"]
    assert task_transition["n"] == 3 and task_transition["discount"] == pytest.approx(0.9**3)
    np.testing.assert_array_equal(task_transition["next_feature"], np.zeros(2217))
    assert terminal.native.calls == 1 and terminal.total_env_steps == 3
    cut = _collector(tmp_path, "cut")
    cut.reset(31, 100, options={})
    cut_transition = cut.step(2)
    assert not cut_transition["terminal"] and cut_transition["collector_cut"]
    assert cut_transition["n"] == 2 and cut_transition["discount"] == pytest.approx(0.9**2)
    np.testing.assert_array_equal(cut_transition["next_feature"], np.full(2217, 33))
    assert cut.native.calls == 2 and cut.total_env_steps == 2
    assert not cut_transition["chain_continues"] and not task_transition["chain_continues"]
    advantages, _ = gae([task_transition["reward"], cut_transition["reward"]],
                         [task_transition["discount"], cut_transition["discount"]], [0, 0],
                         [999, 2], [True, False], [False, False], 0.95)
    assert advantages[0] == pytest.approx(task_transition["reward"])
    assert advantages[1] == pytest.approx(cut_transition["reward"] + 0.9**2 * 2)
    rows = (cut.capture.root / "transitions.jsonl").read_text().splitlines()
    import json
    final = json.loads(rows[-1])
    assert final["next_observation_state"] == [33] * 16
    assert final["reward_native"] == 102  # Actual native reward, independent of shaping.
    np.testing.assert_array_equal(final["applied_action"], np.array(final["requested_action"]) * 0.9)
    assert read_json(cut.capture.root / "capture_manifest.json")["completed"] is False


def test_concurrent_independent_lossless_captures(tmp_path):
    def execute(seed):
        collector = _collector(tmp_path, f"env_{seed}", task_steps=3)
        collector.reset(seed, seed + 1000, options={"appearance_seed": seed})
        collector.step(100)
        expected = np.stack([np.stack([_obs(seed + t)[f"observation.images.{camera}"]
                                      for camera in ("front", "left_wrist", "right_wrist")])
                             for t in range(4)])
        receipt = verify_capture(collector.capture.root, expected_rgb=expected)
        return collector, receipt
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(execute, [5, 81]))
    for collector, receipt in results:
        assert receipt["frames"] == 4 and receipt["env_steps"] == 3
        assert receipt["completed"] and not receipt["training_eligible"]
        assert len(read_json(collector.capture.root / "pixel_hashes.json")["frame_hashes"]) == 4
        assert read_json(collector.capture.root / "capture_manifest.json")["raw_pixel_hashes_sha256"]
        rows = (collector.capture.root / "transitions.jsonl").read_text().splitlines()
        assert len(rows) == 3
    assert results[0][0].capture.root != results[1][0].capture.root
    assert not np.array_equal(results[0][0].env.actions, results[1][0].env.actions)


def test_protocol_hash_mismatch_rejected(tmp_path, monkeypatch):
    from roboloop_rl.runtime import protocol
    monkeypatch.setattr(protocol, "source_files", lambda: [])
    path = tmp_path / "config.yaml"
    path.write_text("output_root: unused\nseed: 1\n")
    protocol.initialize_protocol(path, tmp_path / "run")
    protocol.initialize_protocol(path, tmp_path / "run")
    path.write_text("output_root: unused\nseed: 2\n")
    with pytest.raises(ValueError, match="Protocol/hash mismatch"):
        protocol.initialize_protocol(path, tmp_path / "run")


def test_implementation_hash_mismatch_rejected(tmp_path, monkeypatch):
    from roboloop_rl.runtime import protocol
    source = tmp_path / "runtime.py"
    source.write_text("VERSION = 1\n")
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    monkeypatch.setattr(protocol, "source_files", lambda: [source])
    monkeypatch.setattr(protocol.subprocess, "check_output",
                        lambda *args, **kwargs: "test-head\n" if kwargs.get("text") else b"test-diff\n")
    config = tmp_path / "config.yaml"
    config.write_text("output_root: unused\n")
    protocol.initialize_protocol(config, tmp_path / "run")
    source.write_text("VERSION = 2\n")
    with pytest.raises(ValueError, match="Implementation source/hash mismatch"):
        protocol.initialize_protocol(config, tmp_path / "run")


def _write_parallel20k_checkpoint(path, action_dim=8, step=20000, weights=b"weights"):
    import hashlib
    import json
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(weights)
    (path / "train_config.yaml").write_text("processor: local\n")
    (path / "reki_stats.safetensors").write_bytes(b"stats")
    (path / "training_state.json").write_text(json.dumps({"step": step}))
    (path / "reki_inference.json").write_text(json.dumps({
        "dataset": "public100", "state_dim": 8, "action_dim": action_dim,
        "embodiment": "a3_left_joint", "control_mode": "absolute joint",
        "prompt_fps": 20, "n_action_steps": 20, "chunk_size": 20,
        "camera_keys": ["camera_top", "camera_wrist_left", "camera_wrist_right"],
    }))
    return hashlib.sha256(weights).hexdigest()


def test_checkpoint_source_parallel20k_returns_path_and_receipt(tmp_path):
    from roboloop_rl.runtime.native import checkpoint_source
    expected = _write_parallel20k_checkpoint(tmp_path / "ckpt")
    config = dict(checkpoint_format="parallel20k",
                  base_checkpoint=str(tmp_path / "ckpt"),
                  base_weight_sha256=expected)
    path, receipt = checkpoint_source(config)
    assert path == (tmp_path / "ckpt").resolve()
    assert receipt == dict(sha256=expected, step=20000)


def test_checkpoint_source_parallel20k_rejects_wrong_action_dim(tmp_path):
    from roboloop_rl.runtime.native import checkpoint_source
    expected = _write_parallel20k_checkpoint(tmp_path / "ckpt", action_dim=7)
    config = dict(checkpoint_format="parallel20k",
                  base_checkpoint=str(tmp_path / "ckpt"),
                  base_weight_sha256=expected)
    with pytest.raises(ValueError, match="8D/20Hz"):
        checkpoint_source(config)


def test_checkpoint_source_parallel20k_rejects_wrong_step(tmp_path):
    from roboloop_rl.runtime.native import checkpoint_source
    expected = _write_parallel20k_checkpoint(tmp_path / "ckpt", step=19999)
    config = dict(checkpoint_format="parallel20k",
                  base_checkpoint=str(tmp_path / "ckpt"),
                  base_weight_sha256=expected)
    with pytest.raises(ValueError, match="20000-step"):
        checkpoint_source(config)


def test_checkpoint_source_parallel20k_rejects_hash_mismatch(tmp_path):
    from roboloop_rl.runtime.native import checkpoint_source
    _write_parallel20k_checkpoint(tmp_path / "ckpt")
    config = dict(checkpoint_format="parallel20k",
                  base_checkpoint=str(tmp_path / "ckpt"),
                  base_weight_sha256="0" * 64)
    with pytest.raises(ValueError, match="hash differs"):
        checkpoint_source(config)


@pytest.mark.parametrize("arm,class_name", [("fpo", "FPOLearner"), ("ppo", "PPOLearner"), ("sac", "SACLearner")])
def test_learner_factory_passes_registered_seed(monkeypatch, arm, class_name):
    from roboloop_rl.runtime import worker

    calls = []
    sentinel = object()
    def construct(config, **kwargs):
        calls.append((config, kwargs))
        return sentinel
    monkeypatch.setattr(worker, class_name, construct)
    config = {"learner_seeds": [20261102]}
    flow = object()
    assert worker.learner_for(arm, config, SimpleNamespace(flow_model=flow)) is sentinel
    assert calls[0][0] is config
    assert calls[0][1]["seed"] == 20261102
    assert calls[0][1]["device"] == "cuda:0"
    assert calls[0][1].get("flow_model") is (flow if arm == "fpo" else None)


def _baseline_config():
    return load_yaml(ROOT / "rl/configs/baselines_v1.yaml")


def test_benchmark_options_medium_and_basic(tmp_path):
    from roboloop_rl.runtime.initialization import benchmark_options
    config = _baseline_config()
    basic = benchmark_options(config)
    assert basic == dict(task="2x5", profile="basic", source_column="1",
                         strict_policy_completion=True, success_hold_steps=20, max_steps=1600)
    config["task"]["profile"] = "medium"
    medium = benchmark_options(config)
    assert medium["profile"] == "medium"
    assert medium["max_steps"] == 1600 and medium["success_hold_steps"] == 20
    config["task"]["task"] = "2x10"
    with pytest.raises(ValueError, match="2x5"):
        benchmark_options(config)
    config["task"]["task"] = "2x5"
    config["task"]["profile"] = "invalid"
    with pytest.raises(ValueError, match="profile"):
        benchmark_options(config)


def _synthetic_policy(path, config, actor_state):
    import hashlib
    import json

    from roboloop.common import sha256
    (path / "native").mkdir(parents=True)
    (path / "native" / "bundle.bin").write_bytes(b"native-bundle")
    torch.save(actor_state, path / "residual_actor.pt")
    (path / "policy.json").write_text(json.dumps(dict(
        algorithm="ppo", residual=config["residual"],
        native_identity=dict(base_weight_sha256=config["base_weight_sha256"]),
        rl_env_steps=20000, rl_gradient_updates=132)))
    files = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*"))
             if p.is_file() and p.name != "identity.json"}
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    (path / "identity.json").write_text(json.dumps(dict(sha256=identity, files=files)))
    return identity


def test_initialize_ppo_actor_warm_start_and_isolation(tmp_path):
    from roboloop_rl.runtime.initialization import initialize_ppo_actor
    from roboloop_rl.runtime.learners import PPOLearner
    config = _baseline_config()
    learner = PPOLearner(config, seed=20261107, device="cpu")
    actor_state = {k: v.clone() for k, v in learner.actor.state_dict().items()}
    bias_key = next(k for k in actor_state if k.endswith("bias"))
    actor_state[bias_key] = torch.full_like(actor_state[bias_key], 0.05)
    path = tmp_path / "policy"
    identity = _synthetic_policy(path, config, actor_state)
    config["initial_policy"] = dict(path=str(path), sha256=identity,
                                    mode="actor_only_fresh_critic_optimizer")
    loaded = []
    native = SimpleNamespace(load_bundle=lambda p: loaded.append(p))
    critic_before = {k: v.clone() for k, v in learner.critic.state_dict().items()}
    receipt = initialize_ppo_actor(config, "ppo", native, learner)
    assert loaded == [path / "native"]
    assert receipt["policy_sha256"] == identity
    assert torch.equal(learner.actor.state_dict()[bias_key],
                       torch.full_like(actor_state[bias_key], 0.05))
    for name, tensor in learner.actor.state_dict().items():
        assert torch.equal(tensor, actor_state[name])
    for name, tensor in learner.critic.state_dict().items():
        assert torch.equal(tensor, critic_before[name])
    assert all(p.requires_grad for p in learner.actor.parameters())
    assert learner.updates == 0
    assert not learner.actor_optimizer.state and not learner.critic_optimizer.state
    # Independent gate mutation must not propagate to a fresh main initialization.
    for p in learner.actor.parameters():
        p.data.fill_(-7.0)
    main_learner = PPOLearner(config, seed=20261107, device="cpu")
    receipt2 = initialize_ppo_actor(config, "ppo", native, main_learner)
    assert receipt2["policy_sha256"] == identity
    for name, tensor in main_learner.actor.state_dict().items():
        assert torch.equal(tensor, actor_state[name])
    assert main_learner.updates == 0
    assert not main_learner.actor_optimizer.state and not main_learner.critic_optimizer.state


def test_initialize_ppo_actor_rejects_tampered_snapshot(tmp_path):
    from roboloop_rl.runtime.initialization import initialize_ppo_actor
    from roboloop_rl.runtime.learners import PPOLearner
    config = _baseline_config()
    learner = PPOLearner(config, seed=20261107, device="cpu")
    path = tmp_path / "policy"
    identity = _synthetic_policy(path, config, learner.actor.state_dict())
    config["initial_policy"] = dict(path=str(path), sha256=identity,
                                    mode="actor_only_fresh_critic_optimizer")
    (path / "residual_actor.pt").write_bytes(b"tampered")
    native = SimpleNamespace(load_bundle=lambda p: None)
    with pytest.raises(ValueError, match="identity mismatch"):
        initialize_ppo_actor(config, "ppo", native, learner)


def test_independent_fleet_lora_job_omits_initial_policy():
    config = load_yaml(ROOT / "rl/configs/jobs/ppo-fleet-lora-independent-s20261107.yaml")
    assert "initial_policy" not in config
    assert config["experiment_id"] == (
        "ppo_fleet_lora_independent_v1_20261104-ppo-fleet-lora-independent-s20261107")


def test_initialize_ppo_actor_without_initial_policy_loads_nothing():
    from roboloop_rl.runtime.initialization import initialize_ppo_actor
    from roboloop_rl.runtime.learners import PPOLearner
    config = _baseline_config()
    assert "initial_policy" not in config
    learner = PPOLearner(config, seed=20261107, device="cpu")
    actor_state = {k: v.clone() for k, v in learner.actor.state_dict().items()}

    def forbidden_bundle(path):
        raise AssertionError("independent initialization must not load a prior bundle")

    def forbidden_load(state, strict=True):
        raise AssertionError("independent initialization must not load actor weights")

    native = SimpleNamespace(load_bundle=forbidden_bundle)
    learner.actor.load_state_dict = forbidden_load
    assert initialize_ppo_actor(config, "ppo", native, learner) is None
    for name, tensor in learner.actor.state_dict().items():
        assert torch.equal(tensor, actor_state[name])
    assert learner.updates == 0
    assert not learner.actor_optimizer.state and not learner.critic_optimizer.state


def test_fresh_combo_lora_initialization_is_pristine():
    from roboloop_rl.lora import LoRALinear, lora_parameters
    from roboloop_rl.runtime.ppo_lora import ComboLoRALearner
    from test_rl_learners import _lora_config, _TinyFlow
    config = _lora_config()
    assert "initial_policy" not in config
    flow = _TinyFlow()
    wrapped = LoRALinear(flow.state_projection, rank=2, alpha=4)
    flow.state_projection = wrapped
    learner = ComboLoRALearner(config, seed=42, device="cpu", flow_model=flow,
                               lora=dict(parameters=lora_parameters({"state_projection": wrapped})))
    mean, log_std = learner.actor(learner._tensor(np.zeros(2217)).reshape(1, -1))
    assert torch.equal(mean, torch.zeros_like(mean))
    assert torch.equal(log_std, torch.full_like(log_std, -1.5))
    assert learner.value(np.zeros(2217)) == 0.
    assert learner.gradient_updates == 0 and learner.updates == 0
    assert not learner.actor_optimizer.state and not learner.critic_optimizer.state
    assert not learner.lora_optimizer.state
    assert torch.equal(wrapped.lora_B, torch.zeros_like(wrapped.lora_B))


def test_fleet_slices_and_scene_partition():
    from roboloop_rl.runtime.parallel import collector_slices, scene_for_episode
    config = dict(budget=dict(training_env_steps_per_run=200003),
                  resources=dict(collector_processes=4),
                  scene_seeds=dict(training_start=40000, training_count=1000))
    assert collector_slices(config) == [50000, 50000, 50000, 50003]
    assert scene_for_episode(config, 1, 0) == (40001, 1)
    assert scene_for_episode(config, 1, 3) == (40013, 13)
    # Global indices wrap inside the registered training scene count.
    assert scene_for_episode(config, 3, 250) == (40003, 1003)


def test_fleet_receipt_ingest_and_tamper_rejected(tmp_path):
    import json

    from roboloop_rl.runtime.parallel import verify_decision_bundle

    from roboloop.common import sha256, write_json
    decisions = tmp_path / "decisions" / "attempt"
    decisions.mkdir(parents=True)
    records = []
    for index, n in enumerate((20, 7)):
        torch.save(dict(n=n, feature=np.zeros(2217)), decisions / f"decision_{index:06d}.pt")
        records.append(dict(decision_index=index, file=f"decision_{index:06d}.pt",
                            sha256=sha256(decisions / f"decision_{index:06d}.pt"), n=n))
    (decisions / "decisions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records))
    write_json(decisions / "manifest.json",
               dict(decisions=records, records_sha256=sha256(decisions / "decisions.jsonl")))
    receipt = dict(decisions_dir=str(decisions),
                   decisions_manifest_sha256=sha256(decisions / "manifest.json"), env_steps=27)
    rows = verify_decision_bundle(receipt)
    assert [row["n"] for row in rows] == [20, 7]
    (decisions / "decision_000000.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_decision_bundle(receipt)


GPU_UUID0 = "GPU-00000000-0000-0000-0000-ad0faf6ffc6c"
GPU_UUID1 = "GPU-00000000-0000-0000-0000-06111068dcf6"


def _fleet_gpu_config(count, *, assignment="unset", selector="/support/select_eval_egl.py"):
    resources = dict(collector_processes=count, cuda_assignment=dict(ppo=0))
    if assignment != "unset":
        resources["fleet_gpu_assignment"] = assignment
    if selector is not None:
        resources["egl_selector_script"] = selector
    return dict(resources=resources)


def test_fleet_device_assignment_dual_uuid_and_learner_sharing():
    from roboloop_rl.runtime.parallel import fleet_device_assignment
    config = _fleet_gpu_config(2, assignment=dict(learn=GPU_UUID0,
                                                  collectors=[GPU_UUID0, GPU_UUID1]))
    mapping = fleet_device_assignment(config)
    assert mapping == {"learn": GPU_UUID0, "c0": GPU_UUID0, "c1": GPU_UUID1}


@pytest.mark.parametrize("count,assignment", [
    (2, "unset"),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0, GPU_UUID0])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0, GPU_UUID1, GPU_UUID1])),
    (2, dict(collectors=[GPU_UUID0, GPU_UUID1])),
    (2, dict(learn="", collectors=[GPU_UUID0, GPU_UUID1])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0, ""])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0, "0"])),
    (2, dict(learn="0", collectors=[GPU_UUID0, GPU_UUID1])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0, "GPU-not-a-uuid"])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0, GPU_UUID0.lower()])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0, GPU_UUID1.upper()])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0,
                                          "GPU-" + GPU_UUID1[4:].replace("-", "")])),
    (2, dict(learn=GPU_UUID0, collectors=[GPU_UUID0, "GPU-{" + GPU_UUID1[4:] + "}"])),
    (2, dict(learn=GPU_UUID0.upper(), collectors=[GPU_UUID0, GPU_UUID1])),
    (0, dict(learn=GPU_UUID0, collectors=[])),
    (2, GPU_UUID0),
    (2, [GPU_UUID0, GPU_UUID1]),
    (2, "not-a-mapping"),
])
def test_fleet_device_assignment_rejects_invalid(count, assignment):
    from roboloop_rl.runtime.parallel import fleet_device_assignment
    config = _fleet_gpu_config(count, assignment=assignment)
    with pytest.raises(ValueError):
        fleet_device_assignment(config)


def test_fleet_device_assignment_legacy_single_collector():
    from roboloop_rl.runtime.parallel import fleet_device_assignment
    config = _fleet_gpu_config(1)
    assert fleet_device_assignment(config) == {"learn": "0", "c0": "0"}


def test_fleet_worker_environments_explicit_selector_binding(tmp_path, monkeypatch):
    from roboloop_rl.runtime import parallel
    config = _fleet_gpu_config(2, assignment=dict(learn=GPU_UUID0,
                                                  collectors=[GPU_UUID0, GPU_UUID1]))
    base_environment = dict(MUJOCO_EGL_DEVICE_ID="9", A3_EVAL_RENDERING_METADATA="/old.json",
                            MUJOCO_GL="egl", PATH=os.environ["PATH"])
    calls = []
    outputs = iter(("1\n", "2\n"))

    def fake_check_output(argv, env=None, text=None):
        calls.append((argv, dict(env)))
        return next(outputs)

    monkeypatch.setattr(parallel.subprocess, "check_output", fake_check_output)
    environments = parallel.fleet_worker_environments(config, base_environment, tmp_path)
    assert len(calls) == 2  # selector runs per collector only, never for learn
    for i, (argv, env) in enumerate(calls):
        device = GPU_UUID0 if i == 0 else GPU_UUID1
        assert argv[0] == sys.executable and argv[1] == "/support/select_eval_egl.py"
        assert argv[2] == str(tmp_path / "fleet" / f"c{i}" / "gpu_binding.json")
        assert env["CUDA_VISIBLE_DEVICES"] == device
        assert env["A3_EVAL_GPU"] == device and env["A3_EVAL_GPU_LEASE_UUID"] == device
        assert "MUJOCO_EGL_DEVICE_ID" not in env  # cleared before selector invocation
        assert "A3_EVAL_RENDERING_METADATA" not in env
    c0, c1, learn = environments["c0"], environments["c1"], environments["learn"]
    assert c0["MUJOCO_EGL_DEVICE_ID"] == "1" and c1["MUJOCO_EGL_DEVICE_ID"] == "2"
    assert c0["A3_EVAL_RENDERING_METADATA"] == str(tmp_path / "fleet/c0/gpu_binding.json")
    assert c1["A3_EVAL_RENDERING_METADATA"] == str(tmp_path / "fleet/c1/gpu_binding.json")
    assert c0["A3_EVAL_RENDERING_METADATA"] != c1["A3_EVAL_RENDERING_METADATA"]
    assert c0["CUDA_VISIBLE_DEVICES"] == GPU_UUID0 and c1["CUDA_VISIBLE_DEVICES"] == GPU_UUID1
    assert learn["CUDA_VISIBLE_DEVICES"] == GPU_UUID0
    assert learn["A3_EVAL_GPU"] == GPU_UUID0 and learn["A3_EVAL_GPU_LEASE_UUID"] == GPU_UUID0
    assert "MUJOCO_EGL_DEVICE_ID" not in learn and "A3_EVAL_RENDERING_METADATA" not in learn


def test_fleet_worker_environments_invalid_mapping_runs_no_selector(tmp_path, monkeypatch):
    from roboloop_rl.runtime import parallel
    config = _fleet_gpu_config(2, assignment=dict(learn=GPU_UUID0,
                                                  collectors=[GPU_UUID0, GPU_UUID0]))
    calls = []
    monkeypatch.setattr(parallel.subprocess, "check_output",
                        lambda *a, **k: calls.append(a) or "0\n")
    with pytest.raises(ValueError, match="unique"):
        parallel.fleet_worker_environments(config, {}, tmp_path)
    assert calls == []


def test_fleet_worker_environments_explicit_assignment_requires_selector(tmp_path, monkeypatch):
    from roboloop_rl.runtime import parallel
    config = _fleet_gpu_config(2, assignment=dict(learn=GPU_UUID0,
                                                  collectors=[GPU_UUID0, GPU_UUID1]),
                               selector=None)
    calls = []
    monkeypatch.setattr(parallel.subprocess, "check_output",
                        lambda *a, **k: calls.append(a) or "0\n")
    with pytest.raises(ValueError, match="egl_selector_script"):
        parallel.fleet_worker_environments(config, {}, tmp_path)
    assert calls == []


@pytest.mark.parametrize("output", ["-1\n", "not-an-index\n"])
def test_fleet_worker_environments_rejects_bad_selector_output(tmp_path, monkeypatch, output):
    from roboloop_rl.runtime import parallel
    config = _fleet_gpu_config(1, assignment=dict(learn=GPU_UUID0, collectors=[GPU_UUID0]))
    monkeypatch.setattr(parallel.subprocess, "check_output", lambda *a, **k: output)
    with pytest.raises(ValueError, match="non-negative"):
        parallel.fleet_worker_environments(config, {}, tmp_path)


def test_fleet_worker_environments_legacy_fallback(tmp_path, monkeypatch):
    from roboloop_rl.runtime import parallel
    config = _fleet_gpu_config(1)
    monkeypatch.setattr(parallel.subprocess, "check_output",
                        lambda *a, **k: pytest.fail("legacy path must not run the selector"))
    environments = parallel.fleet_worker_environments(config, dict(MUJOCO_GL="egl"), tmp_path)
    assert environments["c0"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert environments["c0"]["MUJOCO_EGL_DEVICE_ID"] == "0"
    assert environments["learn"]["MUJOCO_EGL_DEVICE_ID"] == "0"


def test_fleet_publish_and_collector_load_preserves_local_clock(tmp_path):
    from roboloop_rl.runtime.parallel import load_published, publish_latest
    from roboloop_rl.runtime.ppo_combo import ComboPPOLearner
    from test_rl_learners import _lora_config
    snapshot = tmp_path / "snap"
    (snapshot / "native").mkdir(parents=True)
    publisher = ComboPPOLearner(_lora_config(), seed=42, device="cpu")
    with torch.no_grad():
        publisher.actor.body[-1].bias.fill_(7.)
    torch.save(publisher.actor.state_dict(), snapshot / "residual_actor.pt")
    torch.save(publisher.combo_policy_state(), snapshot / "combo_policy.pt")
    publish_latest(tmp_path / "fleet", snapshot, "identity1")
    latest = read_json(tmp_path / "fleet" / "latest.json")
    assert latest["identity"] == "identity1"
    assert set(latest["files"]) == {"residual_actor.pt", "combo_policy.pt"}
    collector_learner = ComboPPOLearner(_lora_config(), seed=43, device="cpu")
    collector_learner.environment_steps = 1234
    load_published(collector_learner, SimpleNamespace(lora_modules={}),
                   latest["path"], latest["identity"], latest["files"])
    assert collector_learner.policy_version == "identity1"
    assert collector_learner.environment_steps == 1234
    torch.testing.assert_close(collector_learner.actor.body[-1].bias,
                               torch.full_like(collector_learner.actor.body[-1].bias, 7.),
                               rtol=0, atol=0)
    latest["files"]["residual_actor.pt"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        load_published(collector_learner, SimpleNamespace(lora_modules={}),
                       latest["path"], latest["identity"], latest["files"])


def test_combo_collector_integration_clock_budget_and_audit(tmp_path):
    from roboloop_rl.runtime.ppo_combo import ComboPPOLearner
    from test_rl_learners import _combo_config
    config = _combo_config()
    config["reward"]["timeout_completion_bonus"] = 0.2
    config["task"]["episode_max_env_steps"] = 1600
    learner = ComboPPOLearner(config, seed=20261107, device="cpu")
    metadata = dict(run_id="integration", algorithm="ppo", split="training", policy_version="test0",
                    base_weight_sha256="base", protocol_sha256="protocol", task_instruction="task")
    env, native = FakeEnv(200), FakeNative()
    collector = SynchronousCollector(env, native, learner, config, tmp_path / "c" / "trajectories",
                                     tmp_path / "c" / "decisions", metadata)
    collector.reset(3, 100, options={})
    assert learner.environment_steps == 0 and learner.budget_left == 4 and learner.cooldown_left == 0
    row = collector.step(30)
    assert learner.environment_steps == 20
    assert row["n"] == 20 and row["noise_scale"] == 1.0
    assert isinstance(row["value"], float) and len(row["combo_context"]) == 3
    learner.observe(row)
    assert "combo_context" in learner.rollout[0]
    learner.value = lambda feature: 0.12345
    cut = collector.step(3)
    assert learner.environment_steps == 23
    assert cut["n"] == 3 and cut["collector_cut"] and not cut["terminal"]
    assert not cut["chain_continues"] and cut["next_value"] == 0.12345
    rows = [read_json_line for read_json_line in
            (dict(__import__("json").loads(line)) for line in
             (collector.capture.root / "transitions.jsonl").read_text().splitlines())]
    assert len(rows) == 23
    on_rows = [r for r in rows if r["intervention_gate"]]
    assert len(on_rows) <= 20 and {r["decision_index"] for r in on_rows} <= {0}
    off = [r for r in rows if not r["intervention_gate"]]
    for r in off:
        np.testing.assert_array_equal(np.asarray(r["residual_action_left"]), np.zeros(8))
    for key in ("gate_probability", "gate_eligible", "budget_before", "cooldown_before",
                "noise_scale", "entropy_coefficient", "effective_std"):
        assert key in rows[0]
    collector.reset(5, 101, options={})
    assert learner.environment_steps == 23
    assert learner.budget_left == 4 and learner.cooldown_left == 0
    collector.finish(completed=False, outcome="test_done")
