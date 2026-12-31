"""Lead-authored, fail-closed replay and snapshot primitives for skill cases."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

CAMERAS = ("front", "left_wrist", "right_wrist")
BOOKKEEPING = (
    "_step_count", "_success_hold_count", "_source_initially_filled",
    "_safety_stop", "_safety_reason", "_max_recorded_gripper_force",
    "_last_applied_action",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    def encode(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=encode)
        stream.write("\n")


def validate_runtime(plan):
    from a3_dual_arm_sim.sim import env as module
    source = Path(plan["frozen_source"]).resolve()
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError(f"Wrong simulator import: {module.__file__}")
    if sha256(plan["source_manifest"]) != plan["source_manifest_sha256"]:
        raise ValueError("Prior frozen source manifest changed")
    for name, expected in plan["frozen_files"].items():
        if sha256(source / name) != expected:
            raise ValueError(f"Prior runtime changed: {name}")


def read_source(source):
    capture = Path(source["capture_path"])
    if sha256(source["result_path"]) != source["result_sha256"]:
        raise ValueError("Original result changed")
    if sha256(capture / "capture_manifest.json") != source["manifest_sha256"]:
        raise ValueError("Original capture manifest changed")
    manifest = json.loads((capture / "capture_manifest.json").read_text())
    for file, key in (("metadata.json", "metadata_sha256"),
                      ("transitions.jsonl", "transitions_sha256")):
        if sha256(capture / file) != manifest[key]:
            raise ValueError(f"Original capture changed: {file}")
    metadata = json.loads((capture / "metadata.json").read_text())
    rows = [json.loads(line) for line in (capture / "transitions.jsonl").read_text().splitlines()]
    if len(rows) != manifest["env_steps"] or len(rows) != source["steps"]:
        raise ValueError("Original step count mismatch")
    return metadata, rows, manifest


def original_rgb(source, manifest, step):
    for archive in manifest["archives"]:
        if archive["start"] <= step < archive["start"] + archive["count"]:
            path = Path(source["capture_path"]) / archive["file"]
            if sha256(path) != archive["sha256"]:
                raise ValueError("Original RGB archive changed")
            with np.load(path, allow_pickle=False) as data:
                index = step - archive["start"]
                if int(data["frame_index"][index]) != step:
                    raise ValueError("Original RGB frame index mismatch")
                return data["rgb"][index].copy()
    raise ValueError(f"Missing original RGB frame {step}")


def rgb(observation):
    frames = np.stack([observation[f"observation.images.{camera}"] for camera in CAMERAS])
    if frames.shape != (3, 256, 256, 3) or frames.dtype != np.uint8:
        raise ValueError("Wrong three-camera observation contract")
    return frames


def make_env(plan, metadata, variant):
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
    benchmark = make_cookie_benchmark(
        task="2x5", profile=plan["profile"], source_column="1",
        strict_policy_completion=True, success_hold_steps=20, max_steps=1600)
    old_scene = benchmark.config.cookie_transfer
    if variant["kind"] == "thickness":
        if variant["axis"] != 1 or variant["factor"] not in (0.85, 1.15):
            raise ValueError("Unregistered physical size transformation")
        half = list(old_scene.cookie_half_size_m)
        half[1] *= variant["factor"]
        benchmark.config = dataclasses.replace(
            benchmark.config,
            cookie_transfer=dataclasses.replace(old_scene, cookie_half_size_m=tuple(half)))
    elif variant["kind"] not in ("control", "color"):
        raise ValueError("Unknown variation")
    environment = benchmark.create_env(render_cameras=True)
    try:
        observation, _ = environment.reset(
            seed=metadata["scene_seed"], options=metadata["reset_options"])
        if variant["kind"] == "color":
            rgba = np.asarray(variant["rgba"], dtype=float)
            if rgba.shape != (4,) or rgba[3] != 1 or np.any((rgba < 0) | (rgba > 1)):
                raise ValueError("Invalid registered color")
            bodies = set(environment._cookie_bodies)
            geoms = [i for i, body in enumerate(environment.model.geom_bodyid)
                     if int(body) in bodies and environment.model.geom_contype[i] == 0
                     and environment.model.geom_conaffinity[i] == 0]
            if len(geoms) != 80:
                raise ValueError("Expected exactly eighty noncolliding cookie visual geoms")
            environment.model.geom_rgba[geoms] = rgba
            observation = environment._observation()
        from roboloop_rl.runtime.native import verify_renderer
        from roboloop_rl.runtime.process_env import _worker_render_evidence
        renderer = _worker_render_evidence(environment, verify_renderer(environment))
        if (renderer["vendor"] != plan["rendering"]["vendor"]
                or renderer["renderer"] != plan["rendering"]["renderer"]
                or renderer["version"].split()[-1] != plan["rendering"]["driver"]):
            raise RuntimeError(f"Rendering differs from original evaluation: {renderer}")
        if environment.config.control_hz != 20 or environment.config.physics_hz != 1000:
            raise ValueError("Prior evaluation physics/control rates changed")
        return environment, observation, renderer
    except BaseException:
        environment.close()
        raise


def counts(environment):
    target = tuple(environment.privileged_cookie_in_target(i) for i in range(80))
    source = tuple(environment.privileged_cookie_in_source(i) for i in range(80))
    occupancy = environment._target_slot_occupancy(target)
    touches = environment._collection_touches_all_walls(
        target, environment.TARGET_CENTER, environment.TARGET_INNER_HALF_SIZE, is_target=True)
    exact = sum(target) == 10 and sum(source) == 70 and all(i >= 0 for i in occupancy) and touches
    filled = exact if environment.task_config.require_exact_slots else sum(target) == 10 and sum(source) == 70
    filled = filled and environment._target_fill_is_valid(target)
    success = (filled and environment._success_hold_count >= 20 and not environment._safety_stop)
    return dict(target=sum(target), source=sum(source), outside=80 - sum(target) - sum(source),
                success_hold=int(environment._success_hold_count), native_success=bool(success))


def compare_step(observation, info, row):
    if not np.array_equal(observation["observation.state"], np.asarray(row["next_observation_state"], dtype=np.float32)):
        raise ValueError(f"Replay robot state differs at step {row['step']}")
    np.testing.assert_allclose(info["applied_action"], row["applied_action"], rtol=0, atol=1e-12)
    for key in ("cookies_in_target", "cookies_in_source", "success_hold_count", "safety_reason"):
        if info.get(key) != row.get(key):
            raise ValueError(f"Replay {key} differs at step {row['step']}: {info.get(key)} != {row.get(key)}")
    if bool(info["success"]) != row["strict_success"]:
        raise ValueError(f"Replay native success differs at step {row['step']}")


def save_snapshot(environment, observation, directory, recipe):
    import mujoco
    directory.mkdir()
    with (directory / "model.xml").open("x") as stream:
        stream.write(environment.model_xml)
    specification = mujoco.mjtState.mjSTATE_INTEGRATION
    vector = np.empty(mujoco.mj_stateSize(environment.model, specification), dtype=np.float64)
    mujoco.mj_getState(environment.model, environment.data, vector, specification)
    with (directory / "state.npz").open("xb") as stream:
        np.savez_compressed(
            stream, integration=vector, rgb=rgb(observation),
            observation_state=observation["observation.state"], qpos=environment.data.qpos,
            qvel=environment.data.qvel, ctrl=environment.data.ctrl,
            geom_size=environment.model.geom_size, mesh_vert=environment.model.mesh_vert,
            body_mass=environment.model.body_mass, geom_friction=environment.model.geom_friction,
            geom_rgba=environment.model.geom_rgba, cam_pos=environment.model.cam_pos,
            cam_quat=environment.model.cam_quat, cam_fovy=environment.model.cam_fovy)
    metadata = dict(
        recipe=recipe, state_specification=int(specification),
        bookkeeping={key: getattr(environment, key) for key in BOOKKEEPING},
        numpy_rng_state=environment.np_random.bit_generator.state,
        randomization_metadata=environment.randomization_metadata,
        counts=counts(environment), model_xml_sha256=hashlib.sha256(environment.model_xml.encode()).hexdigest(),
        state_sha256=sha256(directory / "state.npz"))
    write_json(directory / "snapshot.json", metadata)
    return metadata


def restore_snapshot(plan, source_metadata, directory):
    import mujoco
    metadata = json.loads((directory / "snapshot.json").read_text())
    if sha256(directory / "state.npz") != metadata["state_sha256"]:
        raise ValueError("Snapshot state changed")
    environment, _, renderer = make_env(plan, source_metadata, metadata["recipe"]["variant"])
    try:
        if hashlib.sha256(environment.model_xml.encode()).hexdigest() != metadata["model_xml_sha256"]:
            raise ValueError("Snapshot model recipe changed")
        with np.load(directory / "state.npz", allow_pickle=False) as data:
            mujoco.mj_setState(environment.model, environment.data, data["integration"],
                              mujoco.mjtState(metadata["state_specification"]))
            for key, value in metadata["bookkeeping"].items():
                setattr(environment, key, np.asarray(value, dtype=float) if key == "_last_applied_action" else value)
            environment.np_random.bit_generator.state = metadata["numpy_rng_state"]
            environment.randomization_metadata = metadata["randomization_metadata"]
            mujoco.mj_forward(environment.model, environment.data)
            observation = environment._observation()
            if not np.array_equal(rgb(observation), data["rgb"]):
                raise ValueError("Restored three-camera RGB differs from snapshot")
            if not np.array_equal(observation["observation.state"], data["observation_state"]):
                raise ValueError("Restored robot state differs from snapshot")
            if counts(environment) != metadata["counts"]:
                raise ValueError("Restored counts/completion differ from snapshot")
        return environment, observation, renderer
    except BaseException:
        environment.close()
        raise


def begin_challenge(environment):
    """New task budget, without silently inheriting a success hold counter."""
    if environment._safety_stop:
        raise ValueError("A safety-stopped snapshot requires an explicit recovery protocol")
    environment._step_count = 0
    environment._success_hold_count = 0
    environment._max_recorded_gripper_force = 0.0
