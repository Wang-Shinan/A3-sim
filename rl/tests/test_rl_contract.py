import numpy as np
import pytest
import torch
from roboloop_rl.capture import EpisodeCapture
from roboloop_rl.contract import (
    discount_chunk,
    fpo_actor_loss,
    gae,
    residual_action,
    sac_target,
    shaped_reward,
    strict_success,
    tanh_normal_log_prob,
)

REWARD = dict(
    frame_discount=0.9,
    potential_scale=0.2,
    strict_success_bonus=1.0,
    safety_failure_penalty=-1.0,
)


@pytest.mark.parametrize("success,expected", [(True, 0.9**2), (False, 0.0)])
def test_progress_potential_does_not_reward_lingering_or_terminal_failure(success, expected):
    # Both success and failure close the potential at the absorbing state.
    counts = [0, 5, 5, 10 if success else 5]
    rewards = [
        shaped_reward(
            counts[i], counts[i + 1],
            success=success and i == 2, safety=False, terminal=i == 2, config=REWARD,
        )
        for i in range(3)
    ]
    assert sum(0.9**i * r for i, r in enumerate(rewards)) == pytest.approx(expected)


def test_v2_timeout_partial_completion_only_on_normal_timeout():
    v2 = dict(REWARD, timeout_completion_bonus=0.2)
    # Normal timeout: bonus pays final placed/10; no bonus without the key or on success/safety.
    assert shaped_reward(4, 5, success=False, safety=False, terminal=True, config=v2) == pytest.approx(0.1 - 0.08)
    assert shaped_reward(4, 5, success=False, safety=False, terminal=True, config=REWARD) == pytest.approx(-0.08)
    assert shaped_reward(9, 10, success=True, safety=False, terminal=True, config=v2) == pytest.approx(1.0 - 0.18)
    assert shaped_reward(5, 5, success=False, safety=True, terminal=True, config=v2) == pytest.approx(-1.0 - 0.1)
    # Non-terminal steps keep pure shaping; mid-episode timeout bonus never leaks.
    assert shaped_reward(4, 5, success=False, safety=False, terminal=False, config=v2) == pytest.approx(
        shaped_reward(4, 5, success=False, safety=False, terminal=False, config=REWARD))
    with pytest.raises(ValueError):
        shaped_reward(10, 10, success=True, safety=False, terminal=False, config=v2)


def test_gae_bootstraps_collector_cut_but_never_crosses_resets():
    # The first task times out: its reset value 999 must be ignored.
    # The next trajectory is a collector cut, so its successor value 2 is used.
    advantage, returns = gae(
        rewards=[1, 2], discounts=[0.9, 0.9], values=[0, 0],
        next_values=[999, 2], terminals=[True, False],
        chain_continues=[False, False], lam=0.95,
    )
    np.testing.assert_allclose(advantage, [1, 3.8])
    np.testing.assert_allclose(returns, [1, 3.8])


def test_variable_length_chunk_and_advantage_chain():
    reward, discount = discount_chunk([1, 2], 0.9)
    assert reward == pytest.approx(2.8)
    assert discount == pytest.approx(0.81)
    advantage, _ = gae(
        [1, 2], [0.9, 0.81], [0, 0], [0, 0],
        [False, True], [True, False], 1.0,
    )
    np.testing.assert_allclose(advantage, [2.8, 2.0])


def test_fpo_ratio_identity_and_gradient_direction():
    old = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    new = old.clone().requires_grad_()
    loss, ratio = fpo_actor_loss(new, old, torch.tensor([1.0, -1.0]), 0.2)
    torch.testing.assert_close(ratio, torch.ones(2))
    loss.backward()
    # Gradient descent must reduce CFM error for positive-advantage actions,
    # and increase it for negative-advantage actions.
    assert (new.grad[0] > 0).all() and (new.grad[1] < 0).all()


def test_squashed_density_and_residual_bounds():
    z = torch.zeros(1, 8)
    logp = tanh_normal_log_prob(z, z, z)
    assert float(logp) == pytest.approx(-4 * np.log(2 * np.pi))
    base = np.zeros((20, 8))
    bounds = np.array([0.03] * 7 + [0.05])
    np.testing.assert_array_equal(residual_action(base, np.zeros(8), bounds), base)
    np.testing.assert_allclose(
        residual_action(base, np.ones(8), bounds), np.broadcast_to(bounds, (20, 8))
    )


def test_sac_task_terminal_and_nonterminal_targets():
    target = sac_target(
        torch.tensor([1.0, 1.0]), torch.tensor([0.9, 0.9]),
        torch.tensor([True, False]), torch.tensor([2.0, 2.0]),
        torch.tensor([3.0, 3.0]), torch.tensor([-1.0, -1.0]), torch.tensor(0.1),
    )
    torch.testing.assert_close(target, torch.tensor([1.0, 2.89]))


def test_full_box_alone_is_not_strict_success():
    info = dict(success=True, cookies_in_target=10, cookies_in_source=69, safety_reason=None)
    assert not strict_success(info)
    info["cookies_in_source"] = 70
    assert strict_success(info)
    info["safety_reason"] = "joint velocity exceeded"
    assert not strict_success(info)


def test_capture_keeps_exact_pre_and_post_rgb_and_excludes_final_split(tmp_path):
    import json

    def observation(value):
        result = {"observation.state": np.full(16, value, dtype=np.float32)}
        result.update({
            f"observation.images.{name}": np.full((256, 256, 3), value, dtype=np.uint8)
            for name in ("front", "left_wrist", "right_wrist")
        })
        return result

    capture = EpisodeCapture(
        tmp_path / "episode",
        dict(
            run_id="test", algorithm="sac", split="final", scene_seed=41000,
            policy_version="step0", base_weight_sha256="base", protocol_sha256="protocol",
            task_instruction="transfer 10 cookies into target box",
            reset_options={}, randomization={},
        ),
    )
    capture.begin(observation(1))
    row = dict(
        decision_index=0, policy_version="step0",
        base_action_left=np.zeros(8), residual_action_left=np.zeros(8),
        requested_action=np.zeros(16), applied_action=np.zeros(16),
        reward_native=0.0, reward_training=0.0, terminated=False, truncated=True,
        task_terminal=True, collector_cut=False, strict_success=False,
        cookies_in_target=0, cookies_in_source=80, success_hold_count=0,
        safety_reason=None, time=0.05,
    )
    capture.append(row, observation(2))
    receipt = capture.finish(completed=True, outcome="task_timeout")
    assert not receipt["training_eligible"]
    assert receipt["observation_frames"] == 2 and receipt["env_steps"] == 1
    with np.load(tmp_path / "episode/frames_000000.npz") as archive:
        assert archive["rgb"].shape == (2, 3, 256, 256, 3)
        assert (archive["rgb"][0] == 1).all() and (archive["rgb"][1] == 2).all()
    saved = json.loads((tmp_path / "episode/transitions.jsonl").read_text())
    assert saved["observation_state"] == [1] * 16
    assert saved["next_observation_state"] == [2] * 16
    with pytest.raises(ValueError, match="twice"):
        capture.finish(completed=True, outcome="task_timeout")
