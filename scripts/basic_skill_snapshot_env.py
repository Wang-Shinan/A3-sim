"""Snapshot-backed factory for the existing exec-isolated ProcessEnv worker."""
from __future__ import annotations

from pathlib import Path

from skill_case_runtime import begin_challenge, restore_snapshot


class SnapshotEnvironment:
    action_mode = "joint_position"

    def __init__(self, plan, metadata, directory):
        self.plan = plan
        self.metadata = metadata
        self.directory = Path(directory)
        self.environment = None

    def __getattr__(self, name):
        environment = self.__dict__.get("environment")
        if environment is None:
            raise AttributeError(name)
        return getattr(environment, name)

    def reset(self, *, seed, options):
        if seed != self.metadata["scene_seed"] or options != self.metadata["reset_options"]:
            raise ValueError("Snapshot reset differs from its registered basic scene")
        if self.environment is not None:
            self.environment.close()
        self.environment, _, _ = restore_snapshot(self.plan, self.metadata, self.directory)
        begin_challenge(self.environment)
        return self.environment._observation(), {}

    def step(self, action):
        return self.environment.step(action)

    def close(self):
        if self.environment is not None:
            self.environment.close()


def make_snapshot_benchmark(**kwargs):
    class SnapshotBenchmark:
        def create_env(self, *, render_cameras):
            if not render_cameras:
                raise ValueError("Basic evaluation requires all three cameras")
            return SnapshotEnvironment(**kwargs)

    return SnapshotBenchmark()
