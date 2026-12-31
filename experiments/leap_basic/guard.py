"""Intervene on an outbound Basic 2x5 carry using only command and sensor history."""
from types import SimpleNamespace

import mujoco
import numpy as np


EMPTY, BILATERAL, UNKNOWN = range(3)
PASS, OBSERVE, REOPEN = range(3)
DECISION_NAMES = ("pass", "observe", "reopen")
LOAD_NAMES = ("empty", "bilateral", "unknown")


def pad_evidence(history):
    pads = np.asarray(history)[:, 12:14]
    if pads.shape != (4, 2) or not np.isfinite(pads).all():
        return UNKNOWN
    if (pads == 0).all():
        return EMPTY
    if (pads >= 0.005).all():
        return BILATERAL
    return UNKNOWN


class CarryGuard:
    def __init__(self, env, table, arm):
        self.table = table
        self.arm = arm
        self.source_close = False
        self.model = env.model
        self.work = mujoco.MjData(env.model)
        self.site = env.model.site("L_eef").id
        from a3_dual_arm_sim.contracts import LEFT_JOINTS
        self.joints = [int(env.model.jnt_qposadr[env.model.joint(name).id]) for name in LEFT_JOINTS]
        # Use A3's actual limiter and shadow only its command state. Never step
        # physics or copy the scene's object positions into the prediction.
        self.limit = type(env)._limit_joint_action
        self.shadow = SimpleNamespace(config=env.config, action_mode=env.action_mode,
                                      _arm_ranges=env._arm_ranges)
        scene = env.config.cookie_transfer
        self.source = np.asarray(scene.source_bin_center_m)
        self.half = np.asarray(scene.source_bin_half_size_m)
        self.target = np.asarray(scene.target_bin_world_position_m[:2])
        self.floor = scene.source_floor_z_m
        self.right = env.current_joint_action[8:].copy()

    def at_source(self, xy):
        # Basic randomizes the source independently by ±10 mm on either axis.
        # Define the tool's working area as the tray footprint plus 15 mm.
        return bool((np.abs(xy - self.source) + 0.011 <= self.half + 0.015).all())

    def track(self, xyz, opening):
        if opening >= 0.46:
            self.source_close = False
        elif opening <= 0.38 and xyz[2] <= self.floor + 0.060 and self.at_source(xyz[:2]):
            self.source_close = True

    def position(self, q):
        self.work.qpos[self.joints] = q[:7]
        mujoco.mj_kinematics(self.model, self.work)
        return self.work.site_xpos[self.site].copy()

    def preview(self, chunk, previous):
        result = []
        self.shadow._last_applied_action = previous
        for row in chunk:
            applied = self.limit(self.shadow, np.r_[row, self.right])
            self.shadow._last_applied_action = applied
            result.append(applied)
        return np.stack(result)

    def select(self, chunk, previous, xyz, opening, history):
        proposed = self.preview(chunk, previous)
        path = np.stack([self.position(q) for q in proposed])
        progress = np.linalg.norm(xyz[:2] - self.target) - np.linalg.norm(path[:, :2] - self.target, axis=1)
        carry = bool(opening < 0.40 and xyz[2] > self.floor + 0.045 and np.any(
            (proposed[:, 7] < 0.42) & (path[:, 1] < self.source[1] - self.half[1] - 0.003)
            & (progress >= 0.018)))
        inside = self.at_source(xyz[:2]) and self.at_source(self.position(previous)[:2])
        load = pad_evidence(history)
        index = ((int(carry) * 2 + int(self.source_close)) * 2 + int(inside)) * 3 + load
        checked = self.table[index]
        # The force-only control uses the identical outbound classifier and
        # recovery primitives. It requires no preceding close over the source.
        threshold = PASS
        if carry and load == EMPTY:
            threshold = REOPEN if inside else OBSERVE
        decision = {"baseline": PASS, "threshold": threshold, "lean": checked}[self.arm]
        record = dict(carry=carry, source_close=self.source_close, inside_source=inside,
                      load=LOAD_NAMES[load], lean=DECISION_NAMES[checked],
                      threshold=DECISION_NAMES[threshold], decision=DECISION_NAMES[decision],
                      table_row=index, measured_xyz=xyz.tolist(), opening=float(opening))
        if decision == PASS:
            return chunk, proposed, record
        # Hold the *previously applied* joint target for one 20-tick period.
        # REOPEN lets REKI see the actual opened gripper at its next observation.
        correction = np.tile(previous[:8], (20, 1))
        if decision == REOPEN:
            correction[:, 7] = 0.70
        return correction, self.preview(correction, previous), record
