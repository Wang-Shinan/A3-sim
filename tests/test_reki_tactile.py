from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

import roboloop.reki_tactile as tactile  # noqa: E402
from roboloop.reki_tactile import (  # noqa: E402
    FORCE_DIM,
    FORCE_FEATURE_DIM,
    ChunkFeedback,
    ForceFeatures,
    TactileA3Policy,
    TactileStateMLP,
    apply_feedback,
)


def unit_stats():
    return ForceFeatures(torch.zeros(FORCE_DIM), torch.ones(FORCE_DIM))


def test_force_features_mask_and_normalize_causal_window():
    features = unit_stats()
    readings = np.full((4, FORCE_DIM), np.nan, dtype=np.float32)
    readings[-1] = 0.0  # an exactly-zero real reading is not missing
    out = features(torch.from_numpy(readings))
    assert out.shape == (FORCE_FEATURE_DIM,)
    x = out.view(4, FORCE_DIM + 1)
    assert not x[:3].any() and not x[:3, -1].any()
    assert not x[3, :FORCE_DIM].any() and x[3, -1].item() == 1.0
    two = features(torch.from_numpy(np.stack([readings, np.full((4, FORCE_DIM), 2.0, np.float32)])))
    assert two.shape == (2, FORCE_FEATURE_DIM)
    assert torch.equal(two[0], out) and two[1, -1].item() == 1.0 and two[1, 0].item() == 2.0
    with pytest.raises(ValueError, match="causal"):
        features(torch.zeros(3, FORCE_DIM))
    with pytest.raises(ValueError, match="18 force-channel"):
        ForceFeatures(torch.zeros(17), torch.ones(18))
    with pytest.raises(ValueError, match="Invalid"):
        ForceFeatures(torch.zeros(18), torch.zeros(18))


def test_tactile_state_mlp_is_parity_at_zero_and_masked():
    proprio = nn.Linear(8, 6)
    mlp = TactileStateMLP(proprio, 6)
    state = torch.randn(3, 8)
    features = torch.randn(3, FORCE_FEATURE_DIM)
    torch.testing.assert_close(mlp(state), proprio(state))
    torch.testing.assert_close(mlp(torch.cat([state, features], -1)), proprio(state))
    with torch.no_grad():
        mlp.touch[-1].bias.fill_(1.0)
    extended = torch.cat([state, features], -1)
    got = mlp(extended)
    valid = features[..., -1:]
    torch.testing.assert_close(got, proprio(state) + valid.expand(-1, 6))
    missing = extended.clone()
    missing[..., -1] = 0.0
    torch.testing.assert_close(mlp(missing), proprio(state))
    torch.testing.assert_close(mlp(state), proprio(state))  # 8-D unextended stays unchanged
    with pytest.raises(ValueError, match="width"):
        mlp(torch.zeros(2, 9))
    torch.manual_seed(0)
    mlp2 = TactileStateMLP(nn.Linear(8, 6), 6)
    torch.manual_seed(0)
    f = torch.randn(1, FORCE_FEATURE_DIM)
    f[..., -1] = 1.0
    mlp2(torch.cat([torch.zeros(1, 8), f], -1)).sum().backward()
    assert mlp2.touch[-1].weight.grad is not None and mlp2.touch[-1].weight.grad.abs().sum() > 0
    assert mlp2.proprio.weight.grad is not None


def test_chunk_feedback_zero_parity_bounds_and_gripper_clip():
    feedback = ChunkFeedback()
    n, s, f, p = torch.randn(8), torch.randn(8), torch.randn(FORCE_FEATURE_DIM), torch.tensor([0.5])
    assert not feedback(n, s, f, p).any()
    with torch.no_grad():
        feedback.net[-1].bias.fill_(10.0)
    delta = feedback(n, s, f, p)
    assert torch.equal(delta, feedback.limit)  # tanh saturates at the bound
    with torch.no_grad():
        feedback.net[-1].bias.fill_(-10.0)
    assert torch.equal(feedback(n, s, f, p), -feedback.limit)
    nominal = torch.zeros(8)
    out = apply_feedback(nominal, delta)
    assert out[7].item() == pytest.approx(0.06)
    out = apply_feedback(nominal, torch.full((8,), -1.0))
    assert out[7].item() == 0.0  # gripper clipped to [0, 1]
    out = apply_feedback(torch.ones(8), torch.full((8,), 1.0))
    assert out[7].item() == 1.0


def observation(force=None):
    obs = {
        "observation.state": np.zeros(8, dtype=np.float32),
        "observation.images.front": np.zeros((4, 4, 3), dtype=np.uint8),
        "observation.images.left_wrist": np.zeros((4, 4, 3), dtype=np.uint8),
        "observation.images.right_wrist": np.zeros((4, 4, 3), dtype=np.uint8),
    }
    if force is not None:
        obs["observation.force"] = force
    return obs


def test_policy_chunks_every_20_steps_and_feedback_runs_each_step(monkeypatch):
    calls, adjusts = [], []
    chunk = np.stack([np.full(8, i, dtype=np.float32) for i in range(20)])

    def fake_predict(reki, images, state, task, features):
        calls.append(features)
        return chunk.copy()

    class FakePolicy(TactileA3Policy):
        def _adjust(self, nominal, state):
            adjusts.append((len(self.queue), self.latest.clone()))
            out = nominal.copy()
            out[0] += 0.01
            return out

    monkeypatch.setattr(tactile, "predict_with_force", fake_predict)
    model = SimpleNamespace(device="cpu", reset=lambda: None)
    policy = FakePolicy(model, unit_stats(), None, use_force=True)
    policy.feedback = object()  # any non-None sentinel keeps _adjust active
    policy.bind_env(SimpleNamespace(current_joint_action=np.arange(16, dtype=np.float64)))

    forces = [np.full(18, i + 1, np.float32) for i in range(3)]
    for i in range(3):
        assert policy.act(observation(forces[i]))[8:].tolist() == list(range(8, 16))
    assert len(calls) == 1  # one chunk for 20 control steps
    assert len(adjusts) == 3
    # Step 1 window has only its own reading; steps 2-3 accumulate causally.
    first = adjusts[0][1].view(4, 19)
    assert first[3, -1] == 1 and not first[:3, -1].any() and first[3, 0].item() == 1.0
    third = adjusts[2][1].view(4, 19)
    assert third[1:4, -1].tolist() == [1, 1, 1] and third[3, 0].item() == 3.0
    for _ in range(17):
        policy.act(observation())
    assert len(calls) == 1 and len(adjusts) == 20
    policy.act(observation(np.ones(18, np.float32)))
    assert len(calls) == 2 and len(adjusts) == 21
    last = adjusts[-1][1].view(4, 19)
    assert last[0, -1].item() == 0  # step 21's history drops the step-3 reading
    assert calls[1] is not None and torch.equal(calls[1], last.flatten())
    policy.reset()
    assert not policy.queue and not policy.force_history and policy.latest is None
    no_force = TactileA3Policy(model, unit_stats(), None, use_force=False)
    no_force.bind_env(SimpleNamespace(current_joint_action=np.zeros(16, dtype=np.float64)))
    no_force.act(observation())
    assert calls[2] is None  # use_force off keeps the native path
