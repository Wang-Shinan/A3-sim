"""A paired, inference-only A3 Basic trial of the frozen tactile A-3591 policy."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "storage-qwen3.5/runs"
ROOT = RUNS / "reki_leap_basic_20261203"
COLUMN = RUNS / "dino_reki_tactile_column_start250_20261202"
RECOVERY = RUNS / "dino_reki_tactile_basic_recovery250_20261202"
ARMS = ("baseline", "threshold", "lean")
FRESH = tuple(range(38240, 38248))
DIAGNOSTIC = (38100, 38110)
SEEDS = DIAGNOSTIC + FRESH
TASK = "transfer 10 cookies into target box"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def register():
    blacklist = read(COLUMN / "index/column-start-all-source-seed-blacklist.json")
    known = {s for v in blacklist.values() if isinstance(v, list) for s in v if isinstance(s, int)}
    previous = read(RECOVERY / "index/basic-evaluation-registration.json")
    known.update(previous["blind_seeds"] + previous["historical_seeds"])
    if set(FRESH) & known:
        raise ValueError("Fresh seeds overlap the registered training or evaluation seeds")
    receipt = COLUMN / "train/A/checkpoint-003591/training_state.json"
    adapter = receipt.with_name("tactile-perception.safetensors")
    parent = read(RECOVERY / "plan.json")["lineage"]
    assert sha(receipt) == parent["checkpoint"]["sha256"] and sha(adapter) == parent["adapter"]["sha256"]
    rule = read(ROOT / "rule.json")
    assert rule["rule_sha256"] == sha(HERE / "Carry.lean")
    plan = dict(checkpoint=str(receipt), checkpoint_sha256=sha(receipt),
                adapter_sha256=sha(adapter), rule_sha256=sha(ROOT / "rule.json"),
                sources={name: sha(HERE / name) for name in ("Carry.lean", "guard.py", "pilot.py", "run_worker.sh")},
                registered_utc=datetime.now(timezone.utc).isoformat(), arms=ARMS, fresh=FRESH,
                diagnostic=DIAGNOSTIC, max_steps=1600, control_hz=20, chunk=20, task=TASK,
                primary="native strict success on every fresh seed; diagnostics reported separately",
                detector="Basic source fixture ±10 mm, 15 mm tool margin, 1 mm additional margin; "
                         "sampled FK of rate-limited outbound joint commands, not continuous swept-volume verification",
                recovery="One 20-step hold or source reopen to 0.70, then native policy replans on the real observation",
                evaluation="same seed/RNG across arms, fresh model memory per episode, single candidate per chunk")
    path = ROOT / "plan.json"
    if path.exists():
        old = read(path)
        plan["registered_utc"] = old["registered_utc"]
        if json.loads(json.dumps(plan)) != old:
            raise ValueError("Use a separate registration for a changed trial")
    else:
        with path.open("x") as handle:
            json.dump(plan, handle, indent=2)
    print("REGISTERED", path, sha(path), flush=True)


class Trace:
    """The post-action contact and slot labels are inaccessible to the guard."""
    def __init__(self, policy):
        self.policy = policy
        self.eef, self.pads, self.support, self.slots, self.commands = [], [], [], [], []
        self.initial_z = None

    def add_frame(self, observation, action, info, *, env, **_):
        i = len(self.pads)
        expected = self.policy.expected[i % 20]
        if not np.array_equal(info["applied_action"], expected):
            raise ValueError(f"Sent action and checked limited command differ at {i}")
        if self.initial_z is None:
            self.initial_z = self.reset_z
            self.geom_cookie = np.full(env.model.ngeom, -1, dtype=int)
            for idx, ids in enumerate(env._cookie_collision_geoms):
                self.geom_cookie[list(ids)] = idx
        contacts = env.data.contact.geom[:env.data.ncon]
        fingers = np.isin(contacts, env._left_finger_geoms)
        other = np.r_[contacts[fingers[:, 0], 1], contacts[fingers[:, 1], 0]]
        ids = self.geom_cookie[other]
        ids = ids[ids >= 0]
        supported = bool(np.any(env.cookie_positions[ids, 2] - self.initial_z[ids] > 0.035))
        self.support.append(supported)
        self.pads.append(observation["observation.force"][12:14].copy())
        self.eef.append(observation["observation.eef_pose"][:3].copy())
        self.slots.append(np.asarray(info["target_slot_occupancy"], dtype=np.int16))
        self.commands.append(info["applied_action"].copy())

    def finish(self, score, attempt):
        if len(self.pads) != score.steps or len(self.policy.records) != (score.steps + 19) // 20:
            raise ValueError("Missing step or planning decision")
        near = np.linalg.norm(np.asarray(self.eef)[:, :2] - np.asarray(score.target_bin_pos[:2]), axis=1) < .07
        indices = np.flatnonzero(near)
        visits = [v for v in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if len(v) >= 6]
        support = np.asarray(self.support, bool)
        events = self.policy.records
        for event in events:
            t = event["tick"]
            event["pre_contact_and_lift_offline"] = bool(t > 0 and support[t - 1])
        trace = attempt / "trajectory.npz"
        np.savez_compressed(trace, eef_pre=self.eef, pad_pre=self.pads, supported_post=support,
                            slots_post=self.slots, applied_command=self.commands,
                            proposed_chunks=self.policy.proposals)
        write(attempt / "decisions.json", events)
        return dict(visits=len(visits), empty_arrivals=sum(not support[v].any() for v in visits),
                    interventions=sum(e["decision"] != "pass" for e in events),
                    supported_interventions=sum(e["decision"] != "pass" and e["pre_contact_and_lift_offline"] for e in events),
                    choices=dict(Counter(e["decision"] for e in events)),
                    decisions_sha256=sha(attempt / "decisions.json"), trajectory_sha256=sha(trace))


def make_policy(model, arm, table):
    import torch
    from guard import CarryGuard
    from tactile_perception_native import TactilePerceptionA3Policy

    class PilotPolicy(TactilePerceptionA3Policy):
        def bind_env(self, env):
            super().bind_env(env)
            self.env = env
            self.guard = CarryGuard(env, table, arm)

        def reset(self, context=None):
            super().reset(context)
            self.tick = 0
            self.records, self.proposals = [], []

        def act(self, observation, task):
            if task != TASK:
                raise ValueError("Unexpected task text")
            self.xyz = observation["observation.eef_pose"][:3].copy()
            self.opening = float(observation["observation.state"][7])
            self.guard.track(self.xyz, self.opening)
            action = super().act(observation, task)
            self.tick += 1
            self.env.render_cameras = not self.queue
            return action

        def _predict_chunk(self, images, state, task):
            if self.tick == 0:
                self.first = dict(images={k: digest(v) for k, v in images.items()}, state=digest(state),
                                  force=digest(self.measured_history[-1]), rng_cpu=digest(torch.get_rng_state()),
                                  rng_cuda=digest(torch.cuda.get_rng_state().cpu().numpy()))
            raw = super()._predict_chunk(images, state, task)
            if self.tick == 0:
                self.first["raw_chunk"] = digest(raw)
            selected, self.expected, event = self.guard.select(
                raw, self.env.last_applied_action, self.xyz, self.opening, self.measured_history)
            self.proposals.append(raw.copy())
            self.records.append(dict(tick=self.tick, **event))
            return selected

    return PilotPolicy(model)


def run_worker(rank, count):
    import torch
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
    from column_start_evaluate import load_predictor

    register()
    plan_sha = sha(ROOT / "plan.json")
    table = read(ROOT / "rule.json")["rows"]
    torch.set_num_threads(1)
    model = load_predictor("A")
    job = os.environ["LEAP_JOB"]
    print("A3591_READY", rank, job, torch.cuda.get_device_name(), flush=True)
    for seed in SEEDS[rank::count]:
        for arm in ARMS:
            folder = ROOT / "online" / str(seed) / arm
            folder.mkdir(parents=True, exist_ok=True)
            output = folder / "result.json"
            with (folder / "case.lock").open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if output.exists():
                    assert read(output)["plan_sha256"] == plan_sha
                    continue
                attempt = folder / "attempts" / f"{job}-r{rank}-p{os.getpid()}"
                attempt.mkdir(parents=True)
                policy = make_policy(model, arm, table)
                bench = make_cookie_benchmark("2x5", profile="basic", source_column="1", prompt_style="training",
                    strict_policy_completion=True, max_steps=1600, success_hold_steps=20,
                    slot_tolerance_m=(0.015, 0.005), wall_contact_tolerance_m=0.03)
                env = bench.create_env(render_cameras=True)
                trace = Trace(policy)
                # Capture the diagnostic zero at the actual reset, after its settling steps.
                bind = policy.bind_env
                def bind_with_trace(environment):
                    bind(environment)
                    trace.reset_z = environment.cookie_positions[:, 2].copy()
                policy.bind_env = bind_with_trace
                try:
                    score = bench.run_episode(policy, seed, env=env, diagnostic=trace)
                    evidence = trace.finish(score, attempt)
                finally:
                    env.close()
                result = dict(seed=seed, arm=arm, job=job, attempt=str(attempt), plan_sha256=plan_sha,
                              first_input=policy.first, score=score.to_dict(), **evidence)
                write(attempt / "result.json", result)
                write(output, result)
                print("FINISHED", seed, arm, score.success, evidence["empty_arrivals"], evidence["choices"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--worker", type=int, nargs=2, metavar=("RANK", "COUNT"))
    args = parser.parse_args()
    if args.register:
        register()
    elif args.worker:
        run_worker(*args.worker)
    else:
        parser.error("Choose --register or --worker")
