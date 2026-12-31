"""CPU serialization tests; actual-model learning gates run separately."""

import copy
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from roboloop_rl.runtime.learners import FPOLearner, PPOLearner, SACLearner
from torch import nn

from roboloop.common import load_yaml


def _config(arm):
    config = load_yaml(Path(__file__).resolve().parents[1] / "configs/baselines_v1.yaml")
    config[arm].update(config["smoke_overrides"][arm])
    return config


def _roundtrip(state):
    stream = io.BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    return torch.load(stream, weights_only=False, map_location="cpu")


def _combo_config():
    config = _config("ppo")
    config["ppo_combo"] = dict(
        max_interventions_per_episode=4, cooldown_decisions=4,
        noise_decay_env_steps=16000, noise_scale_initial=1., noise_scale_final=.1,
        entropy_decay_env_steps=16000, entropy_initial=.001, entropy_final=0.,
        initial_gate_probability=.1, evaluation_gate_threshold=.5,
    )
    return config


def test_combo_hybrid_likelihood_and_masked_entropy():
    from roboloop_rl.contract import tanh_normal_log_prob
    from roboloop_rl.runtime.ppo_combo import hybrid_entropy, hybrid_log_prob
    mean = torch.zeros(3, 8, requires_grad=True)
    log_std = torch.full((3, 8), -1.5)
    z = torch.full((3, 8), .17)
    logits = torch.tensor([-.8, -.8, -.8], requires_grad=True)
    gates, eligible = torch.tensor([0., 1., 0.]), torch.tensor([1., 1., 0.])
    logp = hybrid_log_prob(z, mean, log_std, logits, gates, eligible)
    expected = torch.stack((
        torch.nn.functional.logsigmoid(-logits[0]),
        torch.nn.functional.logsigmoid(logits[1]) + tanh_normal_log_prob(z, mean, log_std)[1],
        logits[2] * 0,
    ))
    torch.testing.assert_close(logp, expected)
    logp[0].backward(retain_graph=True)
    assert torch.equal(mean.grad, torch.zeros_like(mean))
    assert logits.grad[0] != 0
    mean.grad.zero_()
    logits.grad.zero_()
    entropy = hybrid_entropy(mean, log_std, logits, eligible, torch.zeros_like(mean))
    assert entropy[2] == 0
    entropy[2].backward()
    assert torch.equal(mean.grad, torch.zeros_like(mean))
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_combo_decay_budget_cooldown_and_zero_residual():
    from roboloop_rl.runtime.ppo_combo import ComboPPOLearner
    learner = ComboPPOLearner(_combo_config(), seed=42)
    feature = np.zeros(2217, dtype=np.float32)
    with torch.no_grad():
        learner.gate[-1].bias.fill_(40)
        learner.actor.body[-1].bias.fill_(.2)
    positions = []
    start_std = learner.act(feature, deterministic=True)["effective_std"]
    learner.reset_episode()
    for i in range(80):
        action = learner.act(feature, deterministic=True)
        if action["intervention_gate"]:
            positions.append(i)
        else:
            np.testing.assert_array_equal(action["unit_residual"], np.zeros(8))
        learner.advance_env_steps(20)
    assert positions == [0, 5, 10, 15]
    assert learner.budget_left == 0
    learner.environment_steps = 16000
    learner.reset_episode()
    end = learner.act(feature, deterministic=True)
    np.testing.assert_allclose(end["effective_std"], start_std * .1, rtol=1e-6)
    assert end["entropy_coefficient"] == 0
    assert not learner.actor.log_std.requires_grad
    assert learner.budget_left == 3


def test_combo_ratio_uses_behavior_schedule_and_roundtrip_continues():
    from roboloop_rl.runtime.ppo_combo import ComboPPOLearner, hybrid_log_prob
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        learner = ComboPPOLearner(_combo_config(), seed=42)
        scale_parameter = learner.actor.log_std.detach().clone()
        for i in range(12):
            feature = np.full(2217, i / 100, dtype=np.float32)
            action = learner.act(feature)
            learner.advance_env_steps(20)
            next_value = learner.value(feature + .001)
            learner.observe(dict(
                feature=feature, **action, next_value=next_value, reward=float(i % 3) / 10,
                discount=.9995 ** 20, terminal=i == 11, chain_continues=i != 11,
            ))
        rows = learner.rollout
        features = learner._tensor(np.stack([r["feature"] for r in rows]))
        contexts = learner._tensor(np.stack([r["combo_context"] for r in rows]))
        mean, log_std, logits, eligible, _ = learner._distribution(features, contexts)
        logp = hybrid_log_prob(
            learner._tensor(np.stack([r["pre_tanh"] for r in rows])), mean, log_std, logits,
            learner._tensor([r["intervention_gate"] for r in rows]), eligible,
        )
        torch.testing.assert_close(logp.exp() / learner._tensor([r["log_prob"] for r in rows]).exp(),
                                   torch.ones(len(rows)), rtol=1e-5, atol=1e-5)
        # Move current clock; behavior-conditioned probabilities must not change.
        learner.environment_steps = 16000
        _, changed_log_std, _, _, _ = learner._distribution(features, contexts)
        torch.testing.assert_close(log_std, changed_log_std, rtol=0, atol=0)
        state = _roundtrip(learner.state_dict())
        restored = ComboPPOLearner(_combo_config(), seed=42)
        restored.load_state_dict(state)
        _assert_tree_equal(state, restored.state_dict())
        _assert_tree_equal(learner.act(np.zeros(2217)), restored.act(np.zeros(2217)))
        first, second = learner.update(), restored.update()
        assert first == second
        _assert_tree_equal(learner.state_dict(), restored.state_dict())
        assert all(np.isfinite(v) for v in first.values() if isinstance(v, (int, float)))
        torch.testing.assert_close(learner.actor.log_std, scale_parameter, rtol=0, atol=0)
        policy = _roundtrip(learner.combo_policy_state())
        deployed = ComboPPOLearner(_combo_config(), seed=42)
        deployed.actor.load_state_dict(learner.actor.state_dict())
        deployed.load_combo_policy(policy)
        learner.reset_episode()
        for _ in range(8):
            left = learner.act(np.zeros(2217), deterministic=True)
            right = deployed.act(np.zeros(2217), deterministic=True)
            # Value is training-only and is not part of the deployed policy.
            _assert_tree_equal({k: v for k, v in left.items() if k != "value"},
                              {k: v for k, v in right.items() if k != "value"})
    finally:
        torch.set_num_threads(old_threads)


def _lora_config():
    config = _combo_config()
    config["ppo_combo"] = dict(
        max_interventions_per_episode=4, cooldown_decisions=4,
        noise_schedule=dict(type="piecewise_fraction",
                            knots=[[0., 3.], [.7, 1.5], [1., .9]]),
        entropy_schedule=dict(type="linear_fraction", initial=.001, final=0.,
                              end_fraction=1.),
        initial_gate_probability=.3, evaluation_gate_threshold=.5)
    config["lora"] = dict(rank=2, alpha=4, targets=[], actor_lr=.001,
                          actor_betas=[.9, .95], actor_weight_decay=0.,
                          gradient_clip_norm=1., epochs=2, microbatch_decisions=1,
                          cfm_draws=4, clip_ratio=.2, ratio_difference_clip=3.,
                          draws_at="update")
    return config


def _lora_row(learner, index):
    """Deterministic synthetic combo+CFM row; no learner RNG consumption."""
    feature = np.full(2217, .01 * index, dtype=np.float32)
    latent = torch.zeros(1, 20, 32)
    latent[..., :8] = .05 * index
    return dict(
        feature=feature, next_value=learner.value(feature + .01),
        pre_tanh=np.full(8, .02 * index, dtype=np.float32), log_prob=-4.2,
        value=.5, combo_context=np.asarray([1., 0., 3.], dtype=np.float32),
        intervention_gate=1, entropy_coefficient=.001,
        reward=float(index % 3) / 10, discount=.99, terminal=index == 3,
        chain_continues=index != 3,
        context=dict(ca_src=torch.ones(1), ca_src_pos=torch.ones(1),
                     ca_cu=torch.tensor([0., 1.]), ca_start=torch.ones(1)),
        register_snapshot=dict(k=torch.ones(1), v=torch.ones(1),
                               n_valid=torch.tensor([1]), capacity=3),
        state=torch.full((8,), .01 * index), native_action=latent, n=8)


def test_piecewise_fraction_schedule_and_assigned_slice():
    from roboloop_rl.runtime.ppo_combo import ComboPPOLearner, piecewise_value
    knots = [[0., 3.], [.7, 1.5], [1., .9]]
    assert piecewise_value(0., knots) == pytest.approx(3.)
    assert piecewise_value(.35, knots) == pytest.approx(2.25)
    assert piecewise_value(.7, knots) == pytest.approx(1.5)
    assert piecewise_value(1., knots) == pytest.approx(.9)
    assert piecewise_value(-1., knots) == pytest.approx(3.)
    with pytest.raises(ValueError, match="0..1"):
        piecewise_value(.5, [[.1, 1.], [1., .5]])
    config = _lora_config()
    learner = ComboPPOLearner(config, seed=42, assigned_env_steps=50000)
    assert learner.schedule() == pytest.approx((3., .001))
    learner.environment_steps = 35000
    scale, entropy = learner.schedule()
    assert scale == pytest.approx(1.5) and entropy == pytest.approx(0.0003)
    learner.environment_steps = 50000
    assert learner.schedule() == pytest.approx((.9, 0.))
    action = learner.act(np.zeros(2217), deterministic=True)
    np.testing.assert_allclose(action["combo_context"][2], .9)
    # The publisher-side clock must not leak into a collector's deployment.
    deployed = ComboPPOLearner(_lora_config(), seed=43, assigned_env_steps=50000)
    deployed.load_gate_only(dict(gate=learner.gate.state_dict(), config=learner.combo,
                                 environment_steps=50000))
    assert deployed.environment_steps == 0
    assert deployed.schedule()[0] == pytest.approx(3.)


def test_combo_lora_update_freezes_base_and_roundtrips(tmp_path):
    from roboloop_rl.lora import LoRALinear, lora_parameters
    from roboloop_rl.runtime.ppo_lora import ComboLoRALearner
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = _lora_config()
        flow = _TinyFlow()
        wrapped = LoRALinear(flow.state_projection, rank=2, alpha=4)
        flow.state_projection = wrapped
        for name, parameter in flow.named_parameters():
            if "lora_" not in name:
                parameter.requires_grad_(False)
        lora = dict(parameters=lora_parameters({"state_projection": wrapped}))
        learner = ComboLoRALearner(config, seed=42, flow_model=flow, lora=lora)
        frozen = {k: v.detach().clone() for k, v in flow.named_parameters() if "lora_" not in k}
        for i in range(1, 5):
            learner.observe(_lora_row(learner, i))
        assert all("old_cfm" not in row for row in learner.rollout)
        archived = []
        metrics = learner.update(archive_callback=lambda row: archived.append(row))
        assert len(archived) == 4 and all("old_cfm" in row for row in archived)
        assert not learner.rollout
        assert metrics["optimizer_calls"]["lora"] == 2 * 4
        for key in ("lora_loss", "lora_ratio", "lora_new_cfm", "noise_scale"):
            assert key in metrics and np.isfinite(metrics[key])
        assert metrics["noise_scale"] == pytest.approx(3.)  # recorded behavior scale
        assert wrapped.lora_B.grad is not None
        for name, parameter in flow.named_parameters():
            if "lora_" not in name:
                assert parameter.grad is None or not torch.any(parameter.grad)
        for name, tensor in frozen.items():
            torch.testing.assert_close(dict(flow.named_parameters())[name], tensor,
                                       rtol=0, atol=0)
        checkpoint = _roundtrip(learner.state_dict())
        flow2 = copy.deepcopy(flow)
        wrapped2 = flow2.state_projection
        restored = ComboLoRALearner(config, seed=42, flow_model=flow2,
                                    lora=dict(parameters=lora_parameters({"state_projection": wrapped2})))
        restored.load_state_dict(checkpoint)
        _assert_tree_equal(learner.state_dict(), restored.state_dict())
        # Identical synthetic rows produce identical updates without RNG use.
        for i in range(1, 5):
            row = _lora_row(learner, i)
            learner.observe(row)
            restored.observe(copy.deepcopy(row))
        first, second = learner.update(), restored.update()
        assert first == second
        _assert_tree_equal(learner.state_dict(), restored.state_dict())
    finally:
        torch.set_num_threads(old_threads)


def _make_lora_learner(config):
    from roboloop_rl.lora import LoRALinear, lora_parameters
    from roboloop_rl.runtime.ppo_lora import ComboLoRALearner
    flow = _TinyFlow()
    wrapped = LoRALinear(flow.state_projection, rank=2, alpha=4)
    flow.state_projection = wrapped
    for name, parameter in flow.named_parameters():
        if "lora_" not in name:
            parameter.requires_grad_(False)
    lora = dict(parameters=lora_parameters({"state_projection": wrapped}))
    return ComboLoRALearner(config, seed=42, flow_model=flow, lora=lora), flow, wrapped


def _write_capture(root, *, split="training", completed=True, outcome="strict_success",
                   env_steps=40, final_overrides=None):
    import json
    from roboloop.common import sha256, write_json
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "metadata.json", dict(
        split=split, training_eligible=split == "training", scene_seed=1))
    final = dict(strict_success=True, cookies_in_target=10, cookies_in_source=70,
                 safety_reason=None, task_terminal=True, collector_cut=False)
    if final_overrides:
        final.update(final_overrides)
    lines = [json.dumps({"t": i}) for i in range(env_steps - 1)]
    lines.append(json.dumps(final))
    (root / "transitions.jsonl").write_text("\n".join(lines) + "\n")
    write_json(root / "capture_manifest.json", dict(
        schema_version=1, completed=completed, outcome=outcome,
        env_steps=env_steps,
        transitions_sha256=sha256(root / "transitions.jsonl"),
        metadata_sha256=sha256(root / "metadata.json")))
    return root


def _success_row(root, index, learner=None, lora_index=1):
    row = dict(n=20, _capture_path=str(root), _decision_index=index)
    if learner is not None:
        row.update(_lora_row(learner, lora_index))
        row["n"] = 20
    return row


def test_lora_success_selector_complete_and_exclusions(tmp_path):
    from roboloop_rl.runtime.lora_success import successful_lora_indices
    ok = _write_capture(tmp_path / "ok")
    timeout = _write_capture(tmp_path / "timeout", outcome="timeout")
    partial = _write_capture(tmp_path / "partial", outcome="partial_success")
    safety = _write_capture(tmp_path / "safety", outcome="safety_abort")
    cut = _write_capture(tmp_path / "cut", completed=False, outcome="budget_cut")
    rows = [_success_row(ok, 0), _success_row(ok, 1),
            _success_row(timeout, 0), _success_row(partial, 0),
            _success_row(safety, 0), _success_row(cut, 0)]
    # A complete strict-success episode contributes every one of its decisions;
    # failure, partial, safety and budget-cut episodes are silently skipped.
    assert successful_lora_indices(rows) == [0, 1]
    # A second success appends all of its rows too (advantage sign is ignored).
    ok2 = _write_capture(tmp_path / "ok2")
    rows2 = rows + [_success_row(ok2, 0), _success_row(ok2, 1)]
    assert successful_lora_indices(rows2) == [0, 1, 6, 7]


def test_lora_success_selector_rejects_forgery_and_missing_data(tmp_path):
    from roboloop_rl.runtime.lora_success import successful_lora_indices
    from roboloop.common import write_json
    forged = _write_capture(tmp_path / "forged",
                            final_overrides=dict(cookies_in_target=5))
    with pytest.raises(ValueError, match="final task state"):
        successful_lora_indices([_success_row(forged, 0), _success_row(forged, 1)])
    tampered = _write_capture(tmp_path / "tampered")
    with open(tampered / "transitions.jsonl", "a") as stream:
        stream.write('{"extra": true}\n')
    with pytest.raises(ValueError, match="transition hash"):
        successful_lora_indices([_success_row(tampered, 0), _success_row(tampered, 1)])
    badmeta = _write_capture(tmp_path / "badmeta")
    write_json(badmeta / "metadata.json", dict(split="training", tampered=True))
    with pytest.raises(ValueError, match="metadata hash"):
        successful_lora_indices([_success_row(badmeta, 0), _success_row(badmeta, 1)])
    with pytest.raises(Exception):
        successful_lora_indices([dict(n=20, _capture_path=str(tmp_path / "missing"),
                                      _decision_index=0)])
    evalsplit = _write_capture(tmp_path / "evalsplit", split="final")
    with pytest.raises(ValueError, match="Evaluation"):
        successful_lora_indices([_success_row(evalsplit, 0), _success_row(evalsplit, 1)])
    gapped = _write_capture(tmp_path / "gapped")
    with pytest.raises(ValueError, match="complete episode"):
        successful_lora_indices([_success_row(gapped, 1)])
    with pytest.raises(ValueError, match="provenance"):
        successful_lora_indices([dict(n=20)])


def _observe_episodes(learner, episodes):
    """episodes: list of (capture_root, lora_index_base) writing 2 decisions each."""
    index = 0
    for root, base in episodes:
        for decision in range(2):
            row = _success_row(root, decision, learner=learner, lora_index=base + decision)
            learner.observe(row)
            index += 1


def test_lora_success_only_updates_only_selected_decisions(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = _lora_config()
        config["lora"]["successful_episodes_only"] = True
        learner, flow, wrapped = _make_lora_learner(config)
        ok = _write_capture(tmp_path / "ok")
        fail = _write_capture(tmp_path / "fail", outcome="timeout")
        _observe_episodes(learner, [(ok, 1), (fail, 3)])
        seen = []
        inside = [False]
        original_cfm = learner.cfm_losses
        original_epochs = learner._lora_epochs

        def spy(row):
            if inside[0]:
                seen.append(row)
            return original_cfm(row)

        def wrapped_epochs(advantage, eligible_indices=None):
            inside[0] = True
            try:
                return original_epochs(advantage, eligible_indices)
            finally:
                inside[0] = False

        learner.cfm_losses = spy
        learner._lora_epochs = wrapped_epochs
        metrics = learner.update()
        assert metrics["lora_success_filter_enabled"] == 1
        assert metrics["lora_eligible_decisions"] == 2
        assert metrics["lora_excluded_decisions"] == 2
        assert metrics["optimizer_calls"]["lora"] == 2 * 2  # 2 selected x 2 epochs
        assert len(seen) == 4
        selected_paths = {str(row["_capture_path"]) for row in seen}
        assert selected_paths == {str(ok)}
        # PPO consumed all four rows regardless of LoRA eligibility.
        control = _lora_config()
        control_learner, _, _ = _make_lora_learner(control)
        _observe_episodes(control_learner, [(ok, 1), (fail, 3)])
        control_metrics = control_learner.update()
        assert control_metrics["lora_success_filter_enabled"] == 0
        assert control_metrics["lora_eligible_decisions"] == 4
        for branch in ("actor", "critic"):
            assert (metrics["optimizer_calls"][branch]
                    == control_metrics["optimizer_calls"][branch] > 0)
    finally:
        torch.set_num_threads(old_threads)


def test_lora_success_only_all_failed_is_lora_noop(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = _lora_config()
        config["lora"]["successful_episodes_only"] = True
        learner, flow, wrapped = _make_lora_learner(config)
        fail_a = _write_capture(tmp_path / "fa", outcome="timeout")
        fail_b = _write_capture(tmp_path / "fb", outcome="partial_success")
        _observe_episodes(learner, [(fail_a, 1), (fail_b, 3)])
        assert learner.lora_update_indices() == []
        lora_before = {name: p.detach().clone() for name, p in learner.lora_named}
        optimizer_before = copy.deepcopy(learner.lora_optimizer.state_dict())
        sr_step_before = learner.lora_optimizer._sr_step
        metrics = learner.update()
        assert metrics["optimizer_calls"]["lora"] == 0
        assert metrics["lora_eligible_decisions"] == 0
        assert metrics["lora_excluded_decisions"] == 4
        assert metrics["optimizer_calls"]["actor"] > 0
        assert metrics["optimizer_calls"]["critic"] > 0
        for name, p in learner.lora_named:
            torch.testing.assert_close(p, lora_before[name], rtol=0, atol=0)
        _assert_tree_equal(learner.lora_optimizer.state_dict(), optimizer_before)
        assert learner.lora_optimizer._sr_step == sr_step_before
    finally:
        torch.set_num_threads(old_threads)


def _ppo_state(learner):
    return dict(
        actor=copy.deepcopy(learner.actor.state_dict()),
        gate=copy.deepcopy(learner.gate.state_dict()),
        critic=copy.deepcopy(learner.critic.state_dict()),
        actor_optimizer=copy.deepcopy(learner.actor_optimizer.state_dict()),
        critic_optimizer=copy.deepcopy(learner.critic_optimizer.state_dict()),
        generator=learner.generator.get_state().clone(),
    )


def test_lora_success_filter_leaves_ppo_bitwise_unchanged(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        filtered_config = _lora_config()
        filtered_config["lora"]["successful_episodes_only"] = True
        filtered, _, _ = _make_lora_learner(filtered_config)
        legacy, _, _ = _make_lora_learner(_lora_config())
        ok = _write_capture(tmp_path / "ok")
        fail = _write_capture(tmp_path / "fail", outcome="timeout")
        # Two consecutive updates over identical fixed rows: PPO must not
        # depend on which decisions LoRA selects.
        for round_index in range(2):
            _observe_episodes(filtered, [(ok, 1), (fail, 3 + round_index)])
            _observe_episodes(legacy, [(ok, 1), (fail, 3 + round_index)])
            filtered.update()
            legacy.update()
            _assert_tree_equal(_ppo_state(filtered), _ppo_state(legacy))
    finally:
        torch.set_num_threads(old_threads)


def test_lora_gate_probe_selects_first_eligible_decision(tmp_path):
    config = _lora_config()
    config["lora"]["successful_episodes_only"] = True
    learner, _, _ = _make_lora_learner(config)
    fail = _write_capture(tmp_path / "fail", outcome="timeout")
    ok = _write_capture(tmp_path / "ok")
    _observe_episodes(learner, [(fail, 1), (ok, 3)])
    eligible = learner.lora_update_indices()
    assert eligible == [2, 3]
    # The worker gate probes rollout[eligible[0]]; an all-failed rollout
    # yields no probe instead of demanding a failed-only gate change.
    assert learner.rollout[eligible[0]]["_decision_index"] == 0
    empty = _make_lora_learner(config)[0]
    _observe_episodes(empty, [(fail, 1)])
    assert empty.lora_update_indices() == []


def test_lora_success_filter_checkpoint_roundtrip_is_deterministic(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = _lora_config()
        config["lora"]["successful_episodes_only"] = True
        learner, flow, _ = _make_lora_learner(config)
        ok = _write_capture(tmp_path / "ok")
        fail = _write_capture(tmp_path / "fail", outcome="timeout")
        _observe_episodes(learner, [(ok, 1), (fail, 3)])
        learner.update()
        checkpoint = _roundtrip(learner.state_dict())
        flow2 = copy.deepcopy(flow)
        from roboloop_rl.lora import lora_parameters
        restored = type(learner)(config, seed=42, flow_model=flow2, lora=dict(
            parameters=lora_parameters({"state_projection": flow2.state_projection})))
        restored.load_state_dict(checkpoint)
        _assert_tree_equal(learner.state_dict(), restored.state_dict())
        assert restored.lora_options["successful_episodes_only"] is True
        for row in restored.rollout:
            assert "_capture_path" not in row or Path(row["_capture_path"]).exists()
        # Deterministic future update under the restored filter/provenance.
        _observe_episodes(learner, [(ok, 1), (fail, 3)])
        _observe_episodes(restored, [(ok, 1), (fail, 3)])
        first, second = learner.update(), restored.update()
        assert first == second
        _assert_tree_equal(learner.state_dict(), restored.state_dict())
        assert first["lora_eligible_decisions"] == 2
    finally:
        torch.set_num_threads(old_threads)


def _assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _assert_tree_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _assert_tree_equal(x, y)
    else:
        assert a == b


def _transition(learner, i):
    feature = np.full(2217, i / 100, dtype=np.float32)
    action = learner.act(feature)
    return dict(feature=feature, next_feature=feature + .001,
                action=action["unit_residual"], pre_tanh=action["pre_tanh"],
                log_prob=action["log_prob"], value=action["value"],
                next_value=learner.value(feature + .001), reward=float(i % 3) / 10,
                discount=.9995 ** 20, terminal=i == 8, chain_continues=i != 8)


def test_sac_checkpoint_restores_targets_temperature_replay_optimizer_and_rng():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = _config("sac")
        learner = SACLearner(config)
        native_rng = torch.get_rng_state().clone()
        for i in range(9):
            learner.observe(_transition(learner, i))
        first = learner.update()
        assert first is not None and learner.updates == 1
        assert all(np.isfinite(v) for v in first.values() if isinstance(v, float))
        checkpoint = _roundtrip(learner.state_dict())
        restored = SACLearner(config)
        restored.load_state_dict(checkpoint)
        _assert_tree_equal(checkpoint, restored.state_dict())
        before = restored.q1.net[-1].weight.detach().clone()
        assert learner.update() == restored.update()
        assert restored.updates == 2
        assert not torch.equal(before, restored.q1.net[-1].weight)
        _assert_tree_equal(learner.state_dict(), restored.state_dict())
        # Initialization, exploration and replay sampling preserve native torch RNG.
        torch.testing.assert_close(native_rng, torch.get_rng_state(), rtol=0, atol=0)
        changed = copy.deepcopy(config)
        changed["reward"]["frame_discount"] = .9
        with pytest.raises(ValueError, match="protocol"):
            SACLearner(changed).load_state_dict(checkpoint)
        with pytest.raises(ValueError, match="Excluded"):
            learner.observe(dict(_transition(learner, 10), split="final"))
    finally:
        torch.set_num_threads(old_threads)


def test_ppo_checkpoint_restores_optimizer_rollout_and_rng_then_updates():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = _config("ppo")
        learner = PPOLearner(config)
        for i in range(9):
            learner.observe(_transition(learner, i))
        first = learner.update()
        assert first["optimizer_calls"] == dict(actor=2, critic=2, temperature=0)
        for i in range(3):
            learner.observe(dict(_transition(learner, i + 1), chain_continues=i != 2))
        checkpoint = _roundtrip(learner.state_dict())
        restored = PPOLearner(config)
        restored.load_state_dict(checkpoint)
        _assert_tree_equal(checkpoint, restored.state_dict())
        before = restored.actor.body[-1].weight.detach().clone()
        assert learner.update() == restored.update()
        assert restored.updates == 3
        assert not torch.equal(before, restored.actor.body[-1].weight)
        _assert_tree_equal(learner.state_dict(), restored.state_dict())
    finally:
        torch.set_num_threads(old_threads)


class _TinyExpert(nn.Module):
    """Dimension-compatible stand-in testing the real supplied CFM adapter."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.2))

    def expert_modulations(self, cond):
        return cond

    def split_modulation(self, cond):
        return cond

    def register_prepare(self, past, reg, n):
        assert n == 20

    def denoise_first_step_register(self, action, past, mods, k, v):
        return action * self.scale + mods[:, None], None, None, None


class _TinyFlow(nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.vlm_with_expert = _TinyExpert()
        self._time_mlp = nn.Linear(1, 32)
        self.state_projection = nn.Linear(8, 32)
        self.frozen_vlm = nn.Linear(1, 1).requires_grad_(False)

    def _time_sinusoid(self, times):
        return times[:, None]

    def _state_adaln_cond(self, robots, states):
        return self.state_projection(torch.stack(states))

    def _action_embs(self, action):
        return action

    def _velocity(self, output, batch, steps):
        assert batch == 1 and steps == 20
        return output


def _fpo_row(learner, index):
    action = torch.zeros(1, 20, 32)
    action[..., :8] = .1 * index
    feature = np.full(2057, .01 * index, np.float32)
    return dict(feature=feature, reward=float(index) / 10, discount=.99,
                terminal=index == 3, chain_continues=index != 3,
                value=learner.value(feature), next_value=learner.value(feature + .01),
                context=dict(ca_src=torch.ones(1), ca_src_pos=torch.ones(1),
                             ca_cu=torch.tensor([0., 1.]), ca_start=torch.ones(1)),
                register_snapshot=dict(k=torch.ones(1), v=torch.ones(1),
                                       n_valid=torch.tensor([1]), capacity=3),
                state=torch.full((8,), .01 * index), action=action, n=7 + index)


def test_fpo_adapter_checkpoint_restores_native_optimizer_fixed_draws_rng_and_update():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = _config("fpo")
        # The actual-model gate enforces 194430240; this fixture isolates complete
        # adapter serialization using the same CFM function and native optimizer.
        flow = _TinyFlow()
        config["fpo"]["expected_trainable_parameters"] = sum(p.numel() for p in flow.parameters() if p.requires_grad)
        learner = FPOLearner(config, flow_model=flow)
        frozen = copy.deepcopy(flow.frozen_vlm.state_dict())
        for i in range(1, 4):
            learner.observe(_fpo_row(learner, i))
        registers = [copy.deepcopy(r["register_snapshot"]) for r in learner.rollout]
        learner.prepare_fixed_draws()
        from roboloop_rl.contract import fpo_actor_loss
        for row in learner.rollout:
            new = learner.cfm_losses(row).reshape(1, -1)
            _, ratio = fpo_actor_loss(new, row["old_cfm"].reshape(1, -1), torch.ones(1), .2)
            torch.testing.assert_close(ratio, torch.ones(1), rtol=0, atol=0)
        for row, snapshot in zip(learner.rollout, registers, strict=True):
            _assert_tree_equal(row["register_snapshot"], snapshot)
        assert learner.update()["optimizer_calls"]["actor"] == 1
        assert flow.state_projection.weight.grad is not None
        assert flow.frozen_vlm.weight.grad is None
        _assert_tree_equal(flow.frozen_vlm.state_dict(), frozen)
        for i in range(1, 4):
            learner.observe(_fpo_row(learner, i))
        learner.prepare_fixed_draws()
        checkpoint = _roundtrip(learner.state_dict())
        restored = FPOLearner(config, flow_model=copy.deepcopy(flow))
        restored.load_state_dict(checkpoint)
        _assert_tree_equal(checkpoint, restored.state_dict())
        before = restored.flow_model.state_projection.weight.detach().clone()
        old_cfm = restored.cfm_losses(restored.rollout[0]).detach()
        assert learner.update() == restored.update()
        assert restored.updates == 2
        assert not torch.equal(before, restored.flow_model.state_projection.weight)
        new_cfm = restored.cfm_losses(checkpoint["rollout"][0]).detach()
        assert not torch.equal(old_cfm, new_cfm)
        _assert_tree_equal(learner.state_dict(), restored.state_dict())
    finally:
        torch.set_num_threads(old_threads)
