"""CPU-only checks for the lead-authored replay/snapshot primitives."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import skill_case_runtime as runtime


def _obs(state):
    return {"observation.state": np.asarray(state, dtype=np.float32)}


def _row(step=0, state=None, action=None, **overrides):
    row = {
        "step": step,
        "next_observation_state": (state if state is not None
                                   else np.zeros(4, dtype=np.float32)),
        "applied_action": action if action is not None else np.zeros(8),
        "cookies_in_target": 0, "cookies_in_source": 80,
        "success_hold_count": 0, "safety_reason": None,
        "strict_success": False,
    }
    row.update(overrides)
    return row


def _info(**overrides):
    info = {
        "applied_action": np.zeros(8),
        "cookies_in_target": 0, "cookies_in_source": 80,
        "success_hold_count": 0, "safety_reason": None,
        "success": False,
    }
    info.update(overrides)
    return info


def test_compare_step_accepts_exact_match():
    state = np.array([0.1, -0.2, 3.0, 1e-7], dtype=np.float32)
    runtime.compare_step(_obs(state), _info(), _row(state=state))


def test_compare_step_rejects_state_mismatch():
    with pytest.raises(ValueError, match="robot state"):
        runtime.compare_step(_obs([1.0] * 4), _info(), _row(state=np.zeros(4)))


def test_compare_step_action_tolerance_1e12():
    state = np.zeros(4, dtype=np.float32)
    row = _row(action=np.ones(8))
    runtime.compare_step(_obs(state), _info(applied_action=np.ones(8) + 5e-13), row)
    with pytest.raises(Exception):
        runtime.compare_step(_obs(state), _info(applied_action=np.ones(8) + 1e-11), row)


@pytest.mark.parametrize("key,good,bad", [
    ("cookies_in_target", 0, 1),
    ("cookies_in_source", 80, 79),
    ("success_hold_count", 0, 5),
    ("safety_reason", None, "gripper_force"),
])
def test_compare_step_rejects_count_and_safety_mismatch(key, good, bad):
    state = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError, match=key):
        runtime.compare_step(_obs(state), _info(**{key: bad}),
                             _row(**{key: good}))


def test_compare_step_rejects_success_mismatch():
    state = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError, match="success"):
        runtime.compare_step(_obs(state), _info(success=False),
                             _row(strict_success=True))


class _FakeEnv:
    """Counts semantics: 10 target + 70 source, exact slots, walls, 20-step hold."""

    TARGET_CENTER = np.zeros(3)
    TARGET_INNER_HALF_SIZE = np.ones(3)

    def __init__(self, target, source, occupancy=None, walls=True,
                 fill_valid=True, hold=0, safety=False,
                 require_exact_slots=True):
        self._target = target
        self._source = source
        self._occupancy = occupancy if occupancy is not None else [0] * 10
        self._walls = walls
        self._fill_valid = fill_valid
        self._success_hold_count = hold
        self._safety_stop = safety
        self.task_config = SimpleNamespace(require_exact_slots=require_exact_slots)

    def privileged_cookie_in_target(self, i):
        return self._target[i]

    def privileged_cookie_in_source(self, i):
        return self._source[i]

    def _target_slot_occupancy(self, target):
        return self._occupancy

    def _collection_touches_all_walls(self, target, center, half, is_target):
        return self._walls

    def _target_fill_is_valid(self, target):
        return self._fill_valid


def _flags(target, source):
    return [i < target for i in range(80)], [i < source for i in range(80)]


def test_counts_native_success_requires_exact_hold():
    t, s = _flags(10, 70)
    env = _FakeEnv(t, s, hold=20)
    result = runtime.counts(env)
    assert result == dict(target=10, source=70, outside=0,
                          success_hold=20, native_success=True)
    env19 = _FakeEnv(t, s, hold=19)
    assert runtime.counts(env19)["native_success"] is False


def test_counts_wrong_counts_or_unsettled_fail():
    t, s = _flags(10, 70)
    assert runtime.counts(_FakeEnv(*_flags(11, 69), hold=99))["native_success"] is False
    assert runtime.counts(_FakeEnv(*_flags(10, 70), hold=99,
                                         occupancy=[0] * 9 + [-1]))["native_success"] is False
    assert runtime.counts(_FakeEnv(t, s, hold=99, walls=False))["native_success"] is False
    assert runtime.counts(_FakeEnv(t, s, hold=99,
                                   fill_valid=False))["native_success"] is False
    assert runtime.counts(_FakeEnv(t, s, hold=99, safety=True))["native_success"] is False


def test_begin_challenge_resets_budget_not_physics():
    env = SimpleNamespace(_safety_stop=False, _step_count=1600,
                          _success_hold_count=19,
                          _max_recorded_gripper_force=12.5,
                          _last_applied_action=np.ones(8),
                          qpos=np.ones(4))
    runtime.begin_challenge(env)
    assert env._step_count == 0
    assert env._success_hold_count == 0
    assert env._max_recorded_gripper_force == 0.0
    np.testing.assert_array_equal(env._last_applied_action, np.ones(8))
    np.testing.assert_array_equal(env.qpos, np.ones(4))


def test_begin_challenge_refuses_safety_stopped():
    env = SimpleNamespace(_safety_stop=True, _step_count=5)
    with pytest.raises(ValueError, match="safety"):
        runtime.begin_challenge(env)
