#!/usr/bin/env python3
"""Extract real historical states and verify same-runtime rendering/restoration."""
from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from skill_case_runtime import (
    begin_challenge, compare_step, counts, make_env, original_rgb, read_source,
    restore_snapshot, rgb, save_snapshot, sha256, validate_runtime, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "configs/eval/skill_cases_v1_20261109.json"
DEFAULT_OUTPUT = ROOT / "storage/benchmarks/a3_skill_cases_v1_20261109"


def save_image(path, frames):
    triptych = np.concatenate(list(frames), axis=1)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", "768x256", "-i", "pipe:0", "-frames:v", "1", str(path)],
        input=triptych.tobytes(), check=True)


def extract(plan, output):
    receipts = []
    for source in plan["sources"]:
        selected = [fixture for fixture in plan["fixtures"]
                    if fixture["source_id"] == source["source_id"] and fixture["variant"]["kind"] == "control"]
        if not selected:
            continue
        metadata, rows, manifest = read_source(source)
        environment, observation, renderer = make_env(plan, metadata, dict(kind="control"))
        try:
            if not np.array_equal(observation["observation.state"],
                                  np.asarray(rows[0]["observation_state"], dtype=np.float32)):
                raise ValueError("Original reset state differs")
            for step in range(max(fixture["step"] for fixture in selected) + 1):
                if step:
                    environment.render_cameras = False
                    observation, _, _, _, info = environment.step(
                        np.asarray(rows[step - 1]["requested_action"], dtype=float))
                    compare_step(observation, info, rows[step - 1])
                for fixture in selected:
                    if fixture["step"] != step:
                        continue
                    environment.render_cameras = True
                    observation = environment._observation()
                    if not np.array_equal(rgb(observation), original_rgb(source, manifest, step)):
                        raise ValueError(f"Original RGB does not replay: {fixture['case_id']}")
                    directory = output / "cases" / fixture["case_id"]
                    saved = save_snapshot(environment, observation, directory, fixture)
                    save_image(directory / "triptych.png", rgb(observation))
                    receipts.append(dict(
                        **fixture, source_step=step, counts=saved["counts"],
                        renderer=renderer, replay_verified=True, restore_verified=False,
                        image=f"cases/{fixture['case_id']}/triptych.png",
                        state_file=f"cases/{fixture['case_id']}/state.npz",
                        metadata_file=f"cases/{fixture['case_id']}/snapshot.json",
                        snapshot_sha256=saved["state_sha256"]))
                    print("EXTRACTED", fixture["case_id"], saved["counts"], flush=True)
        finally:
            environment.close()
    return receipts


def check_variant(environment, output, variant):
    baseline = output / "cases/approach_control"
    with np.load(baseline / "state.npz", allow_pickle=False) as data:
        for name in ("body_mass", "geom_friction", "cam_pos", "cam_quat", "cam_fovy"):
            np.testing.assert_allclose(getattr(environment.model, name), data[name], rtol=0, atol=1e-12)
        if variant["kind"] == "color":
            for name in ("geom_size", "mesh_vert"):
                np.testing.assert_array_equal(getattr(environment.model, name), data[name])
            np.testing.assert_array_equal(environment.data.qpos, data["qpos"])
            np.testing.assert_array_equal(environment.data.qvel, data["qvel"])
            np.testing.assert_array_equal(environment.data.ctrl, data["ctrl"])
            bodies = set(environment._cookie_bodies)
            cookie = np.array([
                int(body) in bodies and environment.model.geom_contype[i] == 0
                and environment.model.geom_conaffinity[i] == 0
                for i, body in enumerate(environment.model.geom_bodyid)])
            np.testing.assert_array_equal(environment.model.geom_rgba[~cookie], data["geom_rgba"][~cookie])
            np.testing.assert_allclose(environment.model.geom_rgba[cookie],
                                       np.broadcast_to(variant["rgba"], environment.model.geom_rgba[cookie].shape),
                                       rtol=0, atol=1e-7)
            return dict(physics_unchanged=True, only_cookie_visual_rgba_changed=True,
                        collision_geoms_remain_invisible=True)
        np.testing.assert_array_equal(environment.model.geom_rgba, data["geom_rgba"])
        if np.array_equal(environment.model.geom_size, data["geom_size"]):
            raise ValueError("Size variant did not rebuild collision sizes")
        if np.array_equal(environment.model.mesh_vert, data["mesh_vert"]):
            raise ValueError("Size variant did not rebuild meshes")
    old_xml = ET.parse(baseline / "model.xml").getroot()
    new_xml = ET.fromstring(environment.model_xml)
    for name in ("cookie_collision_mesh", "cookie_visual_mesh"):
        path = f"./asset/mesh[@name='{name}']"
        old, new = old_xml.find(path), new_xml.find(path)
        if old is None or new is None or old.attrib["vertex"] == new.attrib["vertex"]:
            raise ValueError(f"Physical size variant did not rebuild {name}")
    if counts(environment)["source"] != 80 or counts(environment)["target"] != 0:
        raise ValueError("Resized initial layout no longer contains all eighty source cookies")
    return dict(visual_and_collision_rebuilt=True, source_count_verified=80,
                mass_friction_cameras_colors_fixed=True, axis="thickness_y", factor=variant["factor"])


def build_variants(plan, output):
    receipts = []
    for fixture in plan["fixtures"]:
        if fixture["variant"]["kind"] == "control":
            continue
        source = next(item for item in plan["sources"] if item["source_id"] == fixture["source_id"])
        metadata, rows, _ = read_source(source)
        environment, observation, renderer = make_env(plan, metadata, fixture["variant"])
        try:
            validation = check_variant(environment, output, fixture["variant"])
            directory = output / "cases" / fixture["case_id"]
            saved = save_snapshot(environment, observation, directory, fixture)
            save_image(directory / "triptych.png", rgb(observation))
            if fixture["variant"]["kind"] == "color":
                environment.render_cameras = False
                after, _, _, _, info = environment.step(np.asarray(rows[0]["requested_action"]))
                compare_step(after, info, rows[0])
                validation["first_recorded_action_physics_matches_control"] = True
            receipts.append(dict(
                **fixture, source_step=0, counts=saved["counts"], renderer=renderer,
                replay_verified=None, restore_verified=False,
                image=f"cases/{fixture['case_id']}/triptych.png",
                state_file=f"cases/{fixture['case_id']}/state.npz",
                metadata_file=f"cases/{fixture['case_id']}/snapshot.json",
                snapshot_sha256=saved["state_sha256"],
                **{f"{fixture['variant']['kind']}_validation": validation}))
            print("VARIANT", fixture["case_id"], validation, flush=True)
        finally:
            environment.close()
    return receipts


def verify_restores(plan, output, receipts):
    for receipt in receipts:
        source = next(item for item in plan["sources"] if item["source_id"] == receipt["source_id"])
        metadata, _, _ = read_source(source)
        directory = output / Path(receipt["state_file"]).parent
        environment, _, _ = restore_snapshot(plan, metadata, directory)
        try:
            receipt["restore_verified"] = True
            if receipt["role"] == "positive_scorer_control_not_model_challenge":
                if not counts(environment)["native_success"]:
                    raise ValueError("Positive scoring control must satisfy original strict completion")
                begin_challenge(environment)
                if counts(environment)["native_success"]:
                    raise ValueError("New challenge inherited a completed success hold")
                receipt["new_challenge_does_not_inherit_success"] = True
            elif receipt["case_id"] in ("failure_recovery", "quantity_underfill", "quantity_overfill"):
                if counts(environment)["native_success"]:
                    raise ValueError("Failure/correction initial state cannot already be successful")
            print("RESTORE_VERIFIED", receipt["case_id"], flush=True)
        finally:
            environment.close()
        write_json(output / "cases" / receipt["case_id"] / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    validate_runtime(plan)
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Output must be new, with an existing parent; preserve previous attempts")
    args.output.mkdir()
    (args.output / "cases").mkdir()
    write_json(args.output / "plan.json", plan)
    receipts = extract(plan, args.output)
    receipts.extend(build_variants(plan, args.output))
    verify_restores(plan, args.output, receipts)
    if {item["case_id"] for item in receipts} != {item["case_id"] for item in plan["fixtures"]}:
        raise ValueError("Incomplete registered case set")
    write_json(args.output / "completion_audit.json", dict(
        passed=True, plan_sha256=sha256(args.plan), cases=receipts,
        builder_sha256=sha256(__file__),
        runtime_sha256=sha256(Path(__file__).with_name("skill_case_runtime.py")),
        model_execution=False, model_scores=[], profile=plan["profile"],
        source="Prior frozen evaluator; exact control RGB/step replay; serial EGL contexts.",
        rendering=plan["rendering"], scoring=plan["scoring"]))
    print("SKILL_CASES_V1_RENDER_AND_RESTORE_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
