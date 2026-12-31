"""Basic-only native baseline protocol checks; CPU-only, no GPU/simulator."""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
spec = importlib.util.spec_from_file_location(
    "evaluate_basic_skill_cases", REPO / "scripts/evaluate_basic_skill_cases.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


def test_protocol_basic_profile_and_noise_seeds():
    plan = harness.protocol()
    assert plan["profile"] == "basic"
    assert plan["policy_noise_seeds"] == [51000, 51001, 51002]
    assert plan["model_execution"] is True
    assert plan["scoring"]["stage_localization"].startswith("not evaluated")
    assert plan["scoring"]["stage_grasp"].startswith("not evaluated")


def test_nine_unique_fixtures_with_expected_counts():
    plan = harness.protocol()
    fixtures = plan["fixtures"]
    assert len(fixtures) == 9
    assert len({f["case_id"] for f in fixtures}) == 9
    expected = {f["case_id"]: f["expected"] for f in fixtures}
    assert expected["approach_control"] == [0, 80]
    assert expected["failure_recovery"] == [0, 80]
    assert expected["quantity_underfill"] == [5, 75]
    assert expected["quantity_overfill"] == [11, 69]
    # Historical color/thickness variants carry through with 0/80 expectations.
    variants = {f["case_id"]: f["variant"]["kind"] for f in fixtures}
    assert sum(v == "color" for v in variants.values()) == 3
    assert sum(v == "thickness" for v in variants.values()) == 2
    # No stage task decomposition: only whole-task and registered task ids.
    tasks = {f["task"] for f in fixtures}
    assert "localization_alignment" not in tasks
    assert "grasp_lift_transport" not in tasks


def test_success_scorer_native_contract():
    good = dict(success=True, safety_reason=None, cookies_in_target=10,
                cookies_in_source=70, success_hold_count=20)
    assert harness.is_success(good) is True
    assert harness.is_success(dict(good, success_hold_count=19)) is False
    assert harness.is_success(dict(good, safety_reason="gripper_force")) is False
    assert harness.is_success(dict(good, cookies_in_target=11)) is False
    assert harness.is_success(dict(good, cookies_in_source=69)) is False
    assert harness.is_success(dict(good, success=False)) is False


def test_summarize_counts_only_expected_cases():
    results = [
        dict(case_id="a", strict_success=True, completed=True),
        dict(case_id="a", strict_success=False, completed=True),
        dict(case_id="a", strict_success=False, completed=False),
        dict(case_id="b", strict_success=True, completed=True),
    ]
    summary = harness.summarize(results, ["a", "b"])
    assert summary["a"] == dict(successes=1, completed=2, infrastructure_errors=1)
    assert summary["b"] == dict(successes=1, completed=1, infrastructure_errors=0)


def _snapshot_env(monkeypatch, tmp_path):
    import basic_skill_snapshot_env as snapshot_module
    calls = []
    fake_env_calls = {}

    class FakeEnv:
        def __init__(self):
            self.closed = 0
            self._budget_reset = 0
            self.steps = []

        def _observation(self):
            return {"observation.state": "fake"}

        def step(self, action):
            self.steps.append(action)
            return "obs", "rew", "term", "trunc", {"applied_action": action}

        def close(self):
            self.closed += 1

    fake = FakeEnv()

    def fake_restore(plan, metadata, directory):
        calls.append(("restore", plan, metadata, directory))
        return fake, "obs", "renderer"

    def fake_begin(env):
        calls.append(("begin", env))
        env._budget_reset += 1

    monkeypatch.setattr(snapshot_module, "restore_snapshot", fake_restore)
    monkeypatch.setattr(snapshot_module, "begin_challenge", fake_begin)
    plan = {"suite_id": "x"}
    metadata = dict(scene_seed=41003, reset_options={"a": 1})
    env = snapshot_module.SnapshotEnvironment(plan, metadata, tmp_path / "case")
    return env, fake, calls, plan, metadata


def test_snapshot_env_rejects_wrong_reset(monkeypatch, tmp_path):
    env, fake, calls, plan, metadata = _snapshot_env(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="registered"):
        env.reset(seed=99999, options=metadata["reset_options"])
    with pytest.raises(ValueError, match="registered"):
        env.reset(seed=metadata["scene_seed"], options={"a": 2})
    assert calls == []


def test_snapshot_env_restore_then_budget_reset(monkeypatch, tmp_path):
    env, fake, calls, plan, metadata = _snapshot_env(monkeypatch, tmp_path)
    obs, info = env.reset(seed=metadata["scene_seed"],
                          options=metadata["reset_options"])
    assert obs == {"observation.state": "fake"} and info == {}
    assert calls == [
        ("restore", plan, metadata, env.directory),
        ("begin", fake),
    ]
    assert fake._budget_reset == 1
    # .step forwards the action unchanged.
    out = env.step([0.1] * 8)
    assert out[4]["applied_action"] == [0.1] * 8 and fake.steps == [[0.1] * 8]
    # .close delegates to the underlying environment.
    env.close()
    assert fake.closed == 1


def test_run_episode_uses_process_env(monkeypatch, tmp_path):
    import inspect
    source = inspect.getsource(harness.run_episode)
    assert "ProcessEnv" in source
    assert "restore_snapshot" not in source.split("ProcessEnv")[-1]


def test_runner_script_syntax():
    script = REPO / "scripts/run_basic_skill_baseline_20261109.sh"
    assert script.is_file()
    import subprocess
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True)
    assert result.returncode == 0
