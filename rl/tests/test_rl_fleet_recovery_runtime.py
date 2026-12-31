"""ProcessEnv IPC isolation and fleet progress-watchdog checks; no GPU required."""

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch


class _FakeEnv:
    """CPU-only stand-in served to a test factory inside the render worker."""

    def __init__(self, task_steps=8, step_seconds=0.0, fail_step=False):
        self.task_steps = task_steps
        self.step_seconds = step_seconds
        self.fail_step = fail_step
        self.action_mode = "joint_position"
        self.current_joint_action = np.r_[np.zeros(8), np.arange(8) + 10.0]
        self.data = SimpleNamespace(time=0.0)
        self.closed = False

    def reset(self, *, seed, options):
        self.seed, self.steps = seed, 0
        self.randomization_metadata = dict(seed=seed, options=options)
        self.data.time = 0.0
        return {"observation.state": np.full(16, seed, dtype=np.float32)}, dict(reset=True)

    def step(self, action):
        if self.step_seconds:
            time.sleep(self.step_seconds)
        if self.fail_step:
            raise RuntimeError("synthetic env step failure")
        self.steps += 1
        self.data.time = self.steps / 20
        obs = {"observation.state": np.full(16, self.seed + self.steps, dtype=np.float32)}
        info = dict(success=False, applied_action=np.asarray(action) * 0.9)
        return obs, 100 + self.steps, False, self.steps == self.task_steps, info

    def close(self):
        self.closed = True


def _fake_benchmark(**kwargs):
    class _Benchmark:
        kwargs_received = kwargs

        def create_env(self, render_cameras=False):
            assert render_cameras is True
            return _FakeEnv(**kwargs)

        action_mode = "joint_position"

    return _Benchmark()


FAKE_FACTORY = "test_rl_fleet_recovery_runtime:_fake_benchmark"


def _make_env(tmp_path, timeout=30.0, **kwargs):
    from roboloop_rl.runtime.process_env import ProcessEnv
    return ProcessEnv(kwargs, timeout_seconds=timeout,
                      log_path=tmp_path / "renderer_process.log",
                      _factory=FAKE_FACTORY)


def test_process_env_reset_step_mirror_state_exactly(tmp_path):
    env = _make_env(tmp_path)
    try:
        assert env.worker_info["pid"] == env.pid != os.getpid()
        assert env.worker_info["cuda_initialized"] is False
        assert env.worker_info["cuda_visible_devices"] == os.environ.get("CUDA_VISIBLE_DEVICES")
        assert env.action_mode == "joint_position"
        assert torch.cuda.is_initialized() is False  # parent stayed CPU-only
        obs, info = env.reset(seed=123, options=dict(k=1))
        np.testing.assert_array_equal(obs["observation.state"], np.full(16, 123, np.float32))
        assert info == dict(reset=True)
        np.testing.assert_array_equal(env.current_joint_action,
                                      np.r_[np.zeros(8), np.arange(8) + 10.0])
        assert env.randomization_metadata == dict(seed=123, options=dict(k=1))
        assert env.data.time == 0.0
        action = np.linspace(-0.5, 0.5, 8)
        next_obs, reward, terminated, truncated, step_info = env.step(action)
        np.testing.assert_array_equal(next_obs["observation.state"],
                                      np.full(16, 124, np.float32))
        assert reward == 101 and terminated is False and truncated is False
        np.testing.assert_allclose(step_info["applied_action"], action * 0.9)
        assert env.data.time == pytest.approx(1 / 20)
    finally:
        env.close()
    assert env._process.poll() is not None


def test_process_env_worker_exception_propagates_traceback(tmp_path):
    env = _make_env(tmp_path, fail_step=True)
    try:
        env.reset(seed=1, options={})
        with pytest.raises(RuntimeError, match="synthetic env step failure"):
            env.step(np.zeros(8))
    finally:
        env.close()


def test_process_env_timeout_kills_only_its_child(tmp_path):
    env = _make_env(tmp_path, timeout=0.5, step_seconds=30.0)
    env.reset(seed=1, options={})
    with pytest.raises(TimeoutError, match="did not respond"):
        env.step(np.zeros(8))
    env._process.wait(timeout=10)
    assert env._process.poll() is not None
    env.close()
    assert env._process.poll() is not None


def test_process_env_close_is_idempotent(tmp_path):
    env = _make_env(tmp_path)
    pid = env.pid
    env.reset(seed=2, options={})
    env.close()
    env.close()
    env._process.wait(timeout=10)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_verify_renderer_routed_into_worker_and_real_env_unchanged(tmp_path):
    from roboloop_rl.runtime.native import verify_renderer
    env = _make_env(tmp_path)
    try:
        env.reset(seed=3, options={})
        # The fake env has no live renderer; the failure text proves the RPC
        # executed inside the child against its own real env object.
        with pytest.raises(RuntimeError, match="Renderer verification requires"):
            verify_renderer(env)
    finally:
        env.close()
    with pytest.raises(RuntimeError, match="Renderer verification requires"):
        verify_renderer(_FakeEnv())
    # A spoofed marker is not enough to be delegated to a worker.
    spoof = SimpleNamespace(_is_process_env=True,
                            verify_renderer=lambda: dict(spoofed=True))
    with pytest.raises(RuntimeError, match="Renderer verification requires"):
        verify_renderer(spoof)


def test_process_env_nested_log_path_and_startup_failure(tmp_path):
    from roboloop_rl.runtime.process_env import ProcessEnv
    nested = tmp_path / "deep" / "dir" / "renderer_process.log"
    env = ProcessEnv(dict(task_steps=1), timeout_seconds=30, log_path=nested,
                     _factory=FAKE_FACTORY)
    env.close()
    assert nested.is_file()
    # A factory that raises reports the child traceback through the RPC error path.
    with pytest.raises(RuntimeError, match="Environment worker failed"):
        ProcessEnv(dict(task_steps=1), timeout_seconds=30,
                   log_path=tmp_path / "fail.log", _factory=FAKE_FACTORY + ":missing")


def test_process_env_popen_failure_closes_pipe_and_log(tmp_path, monkeypatch):
    from roboloop_rl.runtime import process_env
    monkeypatch.setattr(process_env.subprocess, "Popen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no spawn")))
    with pytest.raises(OSError, match="no spawn"):
        process_env.ProcessEnv(dict(), timeout_seconds=1,
                               log_path=tmp_path / "x.log",
                               _factory=FAKE_FACTORY)
    monkeypatch.undo()
    env = _make_env(tmp_path)
    env.close()


def test_process_env_step_coerces_action_to_cpu_numpy(tmp_path, monkeypatch):
    env = _make_env(tmp_path)
    try:
        env.reset(seed=1, options={})
        sent = []
        original = env._request
        def spy(op, payload=None):
            sent.append((op, type(payload)))
            return original(op, payload)
        env._request = spy
        env.step([0.1] * 8)
        assert sent == [("step", np.ndarray)]
    finally:
        env.close()


def _monitors(**overrides):
    monitor = dict(launched=0.0, last_change=0.0, valid=True, completed=False,
                   over_budget=False, advanced=True, counters=(0, 0),
                   backlog=False, collectors_active=True)
    monitor.update(overrides)
    return {"w": monitor}


RESOURCES = dict(worker_startup_grace_seconds=300,
                 collector_no_progress_timeout_seconds=180,
                 learner_no_progress_timeout_seconds=900)


def test_watchdog_frozen_counters_with_fresh_heartbeats_trip():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    # Heartbeat age is irrelevant: counters frozen 400s trips the 180s limit.
    reasons = fleet_stall_reasons(_monitors(last_change=0.0), now=400.0,
                                  resources=RESOURCES)
    assert len(reasons) == 1 and "w" in reasons[0]


def test_watchdog_changed_counters_reset_age():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    monitors = _monitors(last_change=390.0, counters=(100, 1))
    assert fleet_stall_reasons(monitors, now=400.0, resources=RESOURCES) == []


def test_watchdog_startup_grace_then_missing_progress_fails():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    missing = _monitors(valid=False, counters=None)
    assert fleet_stall_reasons(missing, now=100.0, resources=RESOURCES) == []
    reasons = fleet_stall_reasons(missing, now=301.0, resources=RESOURCES)
    assert len(reasons) == 1 and "startup grace" in reasons[0]


def test_watchdog_valid_but_no_useful_work_uses_startup_grace():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    # A valid (0,0) progress file is pre-work; the 180s collector budget must
    # not fire before the 300s startup grace expires.
    cold = _monitors(advanced=False, last_change=0.0, counters=(0, 0))
    assert fleet_stall_reasons(cold, now=200.0, resources=RESOURCES) == []
    reasons = fleet_stall_reasons(cold, now=301.0, resources=RESOURCES)
    assert len(reasons) == 1 and "no useful work" in reasons[0]
    # A restored continuation baseline is likewise not proof of new work.
    resumed = _monitors(advanced=False, last_change=0.0, counters=(70994, 45))
    assert fleet_stall_reasons(resumed, now=200.0, resources=RESOURCES) == []
    reasons = fleet_stall_reasons(resumed, now=301.0, resources=RESOURCES)
    assert len(reasons) == 1 and "no useful work" in reasons[0]


def test_watchdog_over_budget_is_failure_not_exemption():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    over = _monitors(over_budget=True, counters=(3201, 2))
    reasons = fleet_stall_reasons(over, now=10.0, resources=RESOURCES)
    assert len(reasons) == 1 and "exceeded" in reasons[0]
    # Status text alone must not exempt a collector with unfinished counters.
    stale = _monitors(completed=False, last_change=0.0, counters=(3000, 1))
    reasons = fleet_stall_reasons(stale, now=400.0, resources=RESOURCES)
    assert len(reasons) == 1


def test_watchdog_completed_collector_exempt():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    done = _monitors(completed=True, last_change=0.0, counters=(3200, 2))
    assert fleet_stall_reasons(done, now=99999.0, resources=RESOURCES) == []


def test_watchdog_learner_within_limit_ok_and_idle_without_backlog():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    learner = dict(launched=0.0, last_change=500.0, valid=True, completed=False,
                   counters=(1000, 5), backlog=False, collectors_active=True)
    assert fleet_stall_reasons({"learn": learner}, now=900.0,
                               resources=RESOURCES) == []
    # Long-silent learner with nothing queued and live collectors is permitted.
    learner["last_change"] = 0.0
    assert fleet_stall_reasons({"learn": learner}, now=2000.0,
                               resources=RESOURCES) == []
    # Stale learner with queued work fails.
    learner["backlog"] = True
    reasons = fleet_stall_reasons({"learn": learner}, now=2000.0,
                                  resources=RESOURCES)
    assert len(reasons) == 1 and "learner" in reasons[0]
    # Stale learner is also flagged once no collectors remain.
    reasons = fleet_stall_reasons(
        {"learn": dict(learner, backlog=False, collectors_active=False)},
        now=2000.0, resources=RESOURCES)
    assert len(reasons) == 1


def test_watchdog_learner_input_wait_not_startup_time():
    from roboloop_rl.runtime.parallel import advance_progress_monitor, fleet_stall_reasons
    learner = dict(launched=0.0, last_change=0.0, baseline=None, counters=(0, 0),
                   advanced=False, work_expected_since=None)
    # t=1000: collectors alive, nothing ingested yet -> no learner failure.
    monitor = dict(learner, valid=True, completed=False, over_budget=False,
                   backlog=False, collectors_active=True)
    assert fleet_stall_reasons({"learn": monitor}, now=1000.0,
                               resources=RESOURCES) == []
    # A stalled collector in the same poll still fails its own clock.
    collector = dict(launched=0.0, last_change=0.0, valid=True, completed=False,
                     over_budget=False, advanced=False, counters=(0, 0),
                     backlog=False, collectors_active=True)
    reasons = fleet_stall_reasons({"learn": dict(monitor), "c0": collector},
                                  now=1000.0, resources=RESOURCES)
    assert len(reasons) == 1 and "c0" in reasons[0]
    # Missing learner progress still trips the launched-based startup grace.
    missing = dict(monitor, valid=False, counters=None)
    reasons = fleet_stall_reasons({"learn": missing}, now=301.0,
                                  resources=RESOURCES)
    assert len(reasons) == 1 and "startup grace" in reasons[0]
    # First backlog at t=1000 starts the work clock; no immediate failure.
    advance_progress_monitor(learner, (0, 0), 1000.0, work_expected=True)
    assert learner["work_expected_since"] == 1000.0
    queued = dict(monitor, backlog=True,
                  work_expected_since=learner["work_expected_since"])
    assert fleet_stall_reasons({"learn": queued}, now=1000.0,
                               resources=RESOURCES) == []
    # 300s after work first existed with still-zero counters -> failure.
    reasons = fleet_stall_reasons({"learn": dict(queued)}, now=1301.0,
                                  resources=RESOURCES)
    assert len(reasons) == 1 and "no useful work" in reasons[0]
    # No collectors at all also means work is expected immediately.
    lone = dict(monitor, backlog=False, collectors_active=False,
                work_expected_since=1000.0)
    assert fleet_stall_reasons({"learn": lone}, now=1300.0,
                               resources=RESOURCES) == []
    reasons = fleet_stall_reasons({"learn": dict(lone)}, now=1301.0,
                                  resources=RESOURCES)
    assert len(reasons) == 1
    # Work clock clears while nothing is queued, then restarts fresh on the
    # next backlog instead of refreshing every poll.
    advance_progress_monitor(learner, (0, 0), 1100.0, work_expected=False)
    assert learner["work_expected_since"] is None
    advance_progress_monitor(learner, (0, 0), 2000.0, work_expected=True)
    assert learner["work_expected_since"] == 2000.0
    advance_progress_monitor(learner, (0, 0), 2100.0, work_expected=True)
    assert learner["work_expected_since"] == 2000.0


def test_watchdog_learner_stall_age_ignores_input_wait():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    # Advanced learner last worked at t=100, then had no input until backlog
    # arrived at t=1000: the 900s stall limit starts at 1000, not 100.
    learner = dict(launched=0.0, last_change=100.0, valid=True, completed=False,
                   over_budget=False, advanced=True, counters=(5000, 40),
                   backlog=True, collectors_active=True,
                   work_expected_since=1000.0)
    assert fleet_stall_reasons({"learn": learner}, now=1001.0,
                               resources=RESOURCES) == []
    reasons = fleet_stall_reasons({"learn": dict(learner)}, now=1901.0,
                                  resources=RESOURCES)
    assert len(reasons) == 1 and "learner" in reasons[0]


def test_watchdog_disabled_when_keys_missing():
    from roboloop_rl.runtime.parallel import fleet_stall_reasons
    monitors = _monitors(last_change=0.0)
    assert fleet_stall_reasons(monitors, now=1e9, resources={}) == []


def test_exit_failure_early_code0_unmet_budget():
    from roboloop_rl.runtime.parallel import fleet_exit_failure
    assert fleet_exit_failure("learn", 0, dict(env_steps=50000, updates=10),
                              200000, learner=True) is not None
    assert fleet_exit_failure("learn", 0, dict(env_steps=200001, updates=10),
                              200000, learner=True) is not None
    assert fleet_exit_failure("learn", 0, dict(env_steps=200000, updates=0),
                              200000, learner=True) is not None
    assert fleet_exit_failure("learn", 0, dict(env_steps=200000, updates=5),
                              200000, learner=True) is None
    assert fleet_exit_failure("c0", 0, dict(env_steps=40, episodes=1), 40) is None
    assert fleet_exit_failure("c0", 0, dict(env_steps=41, episodes=2), 40) is not None
    assert fleet_exit_failure("c0", 0, dict(env_steps=20, episodes=0), 40) is not None
    assert "exited 1" in (fleet_exit_failure("c1", 1, dict(env_steps=40), 40) or "")
    assert fleet_exit_failure("c1", 0, None, 40) is not None


@pytest.mark.parametrize("name", ["learn", "learner", "custom-learner"])
def test_exit_failure_learner_role_uses_gradient_counters(name):
    from roboloop_rl.runtime.parallel import fleet_exit_failure
    assert fleet_exit_failure(name, 0, dict(env_steps=200000, updates=21258),
                              200000, learner=True) is None
    result = fleet_exit_failure(name, 0, dict(env_steps=200000, updates=0,
                                              episodes=128),
                                200000, learner=True)
    assert result is not None and "gradient update" in result
    assert fleet_exit_failure(name, 0, dict(env_steps=200000, episodes=128),
                              200000, learner=True) is not None
    assert "without progress evidence" in (
        fleet_exit_failure(name, 0, dict(env_steps=200000, updates=None),
                           200000, learner=True) or "")


def test_exit_failure_production_learner_display_name():
    from roboloop_rl.runtime.parallel import fleet_exit_failure
    assert fleet_exit_failure("learner", 0, dict(env_steps=200000,
                                                 updates=21258),
                              200000, learner=True) is None


def test_progress_monitor_baseline_advance_and_regression():
    from roboloop_rl.runtime.parallel import advance_progress_monitor
    monitor = dict(launched=0.0, last_change=0.0, baseline=None, counters=None,
                   advanced=False)
    # Continuation-style restored offset becomes the baseline, not progress.
    assert advance_progress_monitor(monitor, (70994, 45), now=10.0) is None
    assert monitor["baseline"] == (70994, 45) and monitor["advanced"] is False
    # Repeated identical readings do not advance or renew the stall clock.
    assert advance_progress_monitor(monitor, (70994, 45), now=20.0) is None
    assert monitor["last_change"] == 10.0 and monitor["advanced"] is False
    # First strict increase marks useful work.
    assert advance_progress_monitor(monitor, (71034, 45), now=30.0) is None
    assert monitor["advanced"] is True and monitor["last_change"] == 30.0
    # Any later counter decrease within the spawn fails closed.
    assert "regression" in advance_progress_monitor(monitor, (71000, 45), now=40.0)


def _sampler_seam(tmp_path, *, env_steps=70994, receipt_count=46, parent="parentsha",
                  mutate=None):
    from roboloop.common import sha256, write_json
    collector_dir = tmp_path / "fleet" / "c0"
    collector_dir.mkdir(parents=True, exist_ok=True)
    rng = dict(schema_version=1, env_steps=env_steps, receipt_count=receipt_count,
               parent_state_sha256=parent,
               generator=torch.Generator().manual_seed(1234).get_state(),
               cfm_generator=torch.Generator().manual_seed(5678).get_state())
    if mutate:
        rng.update(mutate)
    rng_path = collector_dir / "sampling_rng.pt"
    torch.save(rng, rng_path)
    write_json(tmp_path / "continuation_prepared.json",
               dict(collector_rng_files={"0": dict(path=str(rng_path),
                                                   sha256=sha256(rng_path))}))
    config = dict(continuation=dict(parent_state_sha256=parent))
    learner = SimpleNamespace(generator=torch.Generator(),
                              cfm_generator=torch.Generator())
    paths = dict(collectors=tmp_path / "fleet")
    return config, learner, paths, rng_path, rng


def test_collector_sampler_rng_restore_exact_boundary(tmp_path):
    from roboloop_rl.runtime.parallel import _restore_collector_sampler_rng
    config, learner, paths, rng_path, rng = _sampler_seam(tmp_path)
    receipt = _restore_collector_sampler_rng(config, learner, paths, 0, 70994, 46,
                                             tmp_path)
    torch.testing.assert_close(learner.generator.get_state(), rng["generator"])
    torch.testing.assert_close(learner.cfm_generator.get_state(), rng["cfm_generator"])
    assert receipt["env_steps"] == 70994 and receipt["receipt_count"] == 46
    assert receipt["path"] == str(rng_path)
    # Restored states keep advancing deterministically.
    assert float(torch.rand(1, generator=learner.generator)) == pytest.approx(
        float(torch.rand(1, generator=torch.Generator().set_state(rng["generator"].clone()))))


def test_collector_sampler_rng_rejects_all_mismatches(tmp_path):
    from roboloop_rl.runtime.parallel import _restore_collector_sampler_rng
    base = dict(schema_version=1, env_steps=70994, receipt_count=46,
                parent_state_sha256="parentsha")
    for mutate, keys in (
            (dict(schema_version=2), ("schema",)),
            (dict(env_steps=1), ("env_steps",)),
            (dict(receipt_count=0), ("receipt_count",)),
            (dict(parent_state_sha256="other"), ("parent_state",))):
        config, learner, paths, _, _ = _sampler_seam(tmp_path, mutate=mutate)
        with pytest.raises(ValueError):
            _restore_collector_sampler_rng(config, learner, paths, 0, 70994, 46,
                                           tmp_path)
    # Counter mismatches against the recovered delivered offsets also fail.
    config, learner, paths, _, _ = _sampler_seam(tmp_path)
    with pytest.raises(ValueError):
        _restore_collector_sampler_rng(config, learner, paths, 0, 1, 46, tmp_path)
    with pytest.raises(ValueError):
        _restore_collector_sampler_rng(config, learner, paths, 0, 70994, 45, tmp_path)
    with pytest.raises(ValueError):
        _restore_collector_sampler_rng(
            dict(continuation=dict(parent_state_sha256="other")), learner, paths,
            0, 70994, 46, tmp_path)
    # Missing state file fails closed.
    config, learner, paths, rng_path, _ = _sampler_seam(tmp_path)
    rng_path.unlink()
    with pytest.raises(ValueError, match="sampler RNG"):
        _restore_collector_sampler_rng(config, learner, paths, 0, 70994, 46, tmp_path)
    # Tampered file fails the registry hash check.
    config, learner, paths, rng_path, _ = _sampler_seam(tmp_path)
    torch.save(dict(base, env_steps=99999), rng_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        _restore_collector_sampler_rng(config, learner, paths, 0, 70994, 46, tmp_path)


def test_worker_progress_counters():
    from roboloop_rl.runtime.parallel import worker_progress_counters
    assert worker_progress_counters("learn", dict(env_steps=7, updates=3)) == (7, 3)
    assert worker_progress_counters("c2", dict(env_steps=7, episodes=1)) == (7, 1)
    assert worker_progress_counters("c0", None) is None
    assert worker_progress_counters("c0", dict(heartbeat=1)) is None
    # Malformed or negative fields degrade to missing progress, never raise.
    assert worker_progress_counters("learn", dict(env_steps="x", updates=1)) is None
    assert worker_progress_counters("learn", dict(env_steps=7, updates=None)) is None
    assert worker_progress_counters("c0", dict(env_steps=-1, episodes=0)) is None
    assert worker_progress_counters("c0", dict(env_steps=float("inf"), episodes=0)) is None
    assert worker_progress_counters("c0", dict(env_steps=7.7, episodes=0)) == (7, 0)
