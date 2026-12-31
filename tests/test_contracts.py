from types import SimpleNamespace

import numpy as np
import pytest

from roboloop.data import checked_split, train_statistics
from roboloop.evaluation import summarize
from roboloop.policy import RekiA3Policy


class Predictor:
    def __init__(self, shape=(20, 8)):
        self.shape, self.calls = shape, 0

    def reset(self):
        pass

    def predict(self, **kwargs):
        self.calls += 1
        assert kwargs["state"].shape == (8,)
        assert set(kwargs["images"]) == {"camera_top", "camera_wrist_left", "camera_wrist_right"}
        assert "cookie_positions" not in kwargs
        return np.ones(self.shape)


def observation():
    x = {"observation.state": np.arange(16, dtype=float)}
    x.update(
        {
            f"observation.images.{n}": np.zeros((256, 256, 3), dtype=np.uint8)
            for n in ("front", "left_wrist", "right_wrist")
        }
    )
    return x


def test_right_arm_is_reset_target_and_chunk_is_queued():
    predictor = Predictor()
    p = RekiA3Policy(predictor=predictor)
    reset = np.arange(16, dtype=float) + 0.123
    p.bind_env(SimpleNamespace(current_joint_action=reset))
    for _ in range(20):
        action = p.act(observation())
        np.testing.assert_array_equal(action[:8], np.ones(8))
        np.testing.assert_array_equal(action[8:], reset[8:])
    assert predictor.calls == 1
    p.act(observation())
    assert predictor.calls == 2


def test_other_robot_dimensions_are_rejected_not_sliced():
    p = RekiA3Policy(predictor=Predictor((20, 14)))
    p.bind_env(SimpleNamespace(current_joint_action=np.zeros(16)))
    with pytest.raises(ValueError, match="20x8"):
        p.act(observation())


def test_no_validation_leakage_in_numeric_normalization():
    ids = np.array([0, 1, 2, 3])
    a = np.stack([np.zeros(8), np.ones(8), np.ones(8) * 1e6, np.ones(8) * -1e6])
    stats = train_statistics(a, a, ids, [0, 1])
    np.testing.assert_array_equal(stats["action"]["mean"], np.ones(8) * 0.5)
    np.testing.assert_array_equal(stats["action"]["max"], np.ones(8))
    assert checked_split()["train_episodes"] != checked_split()["validation_episodes"]


def test_timeouts_count_as_policy_failures_and_ci_is_not_zero_probability():
    rows = [dict(completed=True, strict_success=False, final_placed=3) for _ in range(20)]
    m = summarize(rows)
    assert m["strict_success_rate"] == 0
    assert 0.16 < m["wilson95"][1] < 0.162
    assert m["final_placed"] == 60 and m["final_placement_fraction"] == 0.3
    with pytest.raises(ValueError):
        summarize([dict(completed=False)])
