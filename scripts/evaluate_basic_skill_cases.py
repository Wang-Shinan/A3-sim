#!/usr/bin/env python3
"""Basic-only native baseline challenges; never trains or loads RL weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from build_skill_cases_v1 import check_variant, save_image
from skill_case_runtime import (
    begin_challenge, counts, make_env, read_source, restore_snapshot, rgb,
    save_snapshot, sha256, validate_runtime, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_PLAN = ROOT / "configs/eval/skill_cases_v1_20261109.json"
HISTORICAL_CASES = ROOT / "storage/benchmarks/a3_skill_cases_v1_20261109"
TASK = "transfer 10 cookies into target box"
NOISE_SEEDS = (51000, 51001, 51002)


def protocol():
    plan = json.loads(HISTORICAL_PLAN.read_text())
    plan.update(
        suite_id="a3_basic_skill_baseline_v1_20261109", profile="basic",
        scope="Basic development fixtures, native pretrained baseline only.",
        policy_noise_seeds=list(NOISE_SEEDS), model_execution=True,
        initialization=(
            "Fresh basic reset. Recovery/correction cookie poses are transformed "
            "from historical bin-local frames into basic bin frames, then settled "
            "for 50 control steps. Recovery retains historical robot pose/control; "
            "quantity correction starts with the basic home robot. These are "
            "rebuilt fixtures, not exact historical replay."
        ),
    )
    plan["fixtures"] = [
        dict(case_id="approach_control", task="whole_task_reference",
             source_id="success", variant=dict(kind="control"), expected=[0, 80]),
        dict(case_id="failure_recovery", task="failure_recovery",
             source_id="failure", variant=dict(kind="control"), expected=[0, 80]),
        dict(case_id="quantity_underfill", task="quantity_correction_underfill",
             source_id="underfill", variant=dict(kind="control"), expected=[5, 75]),
        dict(case_id="quantity_overfill", task="quantity_correction_overfill",
             source_id="overfill", variant=dict(kind="control"), expected=[11, 69]),
    ]
    for fixture in json.loads(HISTORICAL_PLAN.read_text())["fixtures"]:
        if fixture["variant"]["kind"] != "control":
            plan["fixtures"].append(dict(
                case_id=fixture["case_id"], task=fixture["task"],
                source_id="success", variant=fixture["variant"], expected=[0, 80]))
    plan["scoring"].update(
        policy_history="Cold native history reset for every fixture and noise seed.",
        aggregation="Per-case successes/completed attempts; infrastructure errors excluded and reported.",
        success="Environment info.success AND target=10/source=70 AND no safety; 20-step stable released native contract.",
        task_instruction=TASK, challenge_budget_steps=1600,
        stage_localization="not evaluated: uncalibrated",
        stage_grasp="not evaluated: uncalibrated",
    )
    return plan


def basic_metadata(plan, seed):
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
    from roboloop_rl.runtime.collector import reset_options

    benchmark = make_cookie_benchmark(
        task="2x5", profile="basic", source_column="1",
        strict_policy_completion=True, success_hold_steps=20, max_steps=1600)
    return dict(scene_seed=seed, reset_options=reset_options(benchmark, seed))


def historical_layout(historical, fixture):
    import mujoco

    source = next(s for s in historical["sources"] if s["source_id"] == fixture["source_id"])
    metadata, _, _ = read_source(source)
    env, _, _ = restore_snapshot(
        historical, metadata, HISTORICAL_CASES / "cases" / fixture["case_id"])
    try:
        poses = []
        for index, body in enumerate(env._cookie_bodies):
            if env.privileged_cookie_in_target(index):
                bin_body = env._target_bin_body
                destination = "target"
            elif env.privileged_cookie_in_source(index):
                bin_body = env._source_bin_body
                destination = "source"
            else:
                raise ValueError("Cannot silently rebase a cookie outside both bins")
            rotation = env.data.xmat[bin_body].reshape(3, 3)
            poses.append((
                destination,
                rotation.T @ (env.data.xpos[body] - env.data.xpos[bin_body]),
                rotation.T @ env.data.xmat[body].reshape(3, 3),
            ))
        robot = {}
        for name, address in env._qpos_ids.items():
            robot[address] = float(env.data.qpos[address])
        for joints in env._finger_joints.values():
            for joint in joints:
                address = int(env.model.jnt_qposadr[joint])
                robot[address] = float(env.data.qpos[address])
        return poses, robot, env.data.ctrl.copy(), env._last_applied_action.copy()
    finally:
        env.close()


def transplant(env, layout, retain_robot):
    import mujoco

    poses, robot, ctrl, last_action = layout
    for index, (destination, position, rotation) in enumerate(poses):
        body = env._target_bin_body if destination == "target" else env._source_bin_body
        basis = env.data.xmat[body].reshape(3, 3)
        world_position = env.data.xpos[body] + basis @ position
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, (basis @ rotation).reshape(-1))
        joint = env._cookie_joints[index]
        address = int(env.model.jnt_qposadr[joint])
        # Direct write preserves the historical local z instead of snapping to a slot.
        env.data.qpos[address:address + 7] = np.r_[world_position, quaternion]
    if retain_robot:
        for address, value in robot.items():
            env.data.qpos[address] = value
        env.data.ctrl[:] = ctrl
        env._last_applied_action = last_action
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    hold_action = env.current_joint_action.copy()
    env.render_cameras = False
    for _ in range(50):
        _, _, _, _, info = env.step(hold_action)
        if info.get("safety_reason"):
            raise ValueError(f"Rebuilt fixture unsafe: {info['safety_reason']}")
    env.render_cameras = True


def prepare(output):
    historical = json.loads(HISTORICAL_PLAN.read_text())
    plan = protocol()
    validate_runtime(plan)
    output.mkdir(exist_ok=False)
    (output / "cases").mkdir()
    write_json(output / "plan.json", plan)
    receipts = []
    for fixture in plan["fixtures"]:
        source = next(s for s in plan["sources"] if s["source_id"] == fixture["source_id"])
        metadata = basic_metadata(plan, source["scene_seed"])
        layout = (historical_layout(historical, fixture)
                  if fixture["source_id"] != "success" else None)
        env, obs, renderer = make_env(plan, metadata, fixture["variant"])
        try:
            validation = {}
            if layout is not None:
                transplant(env, layout, fixture["case_id"] == "failure_recovery")
                validation["rebased_bin_local_history_and_settled"] = True
            elif fixture["variant"]["kind"] != "control":
                validation = check_variant(env, output, fixture["variant"])
            begin_challenge(env)
            obs = env._observation()
            initial = counts(env)
            if [initial["target"], initial["source"]] != fixture["expected"]:
                raise ValueError(f"Wrong basic initial counts: {fixture['case_id']}: {initial}")
            if initial["outside"] or initial["native_success"]:
                raise ValueError("Invalid challenge initial state")
            if layout is not None:
                for index in range(80):
                    linear, angular = env._cookie_speed(index)
                    if linear > 0.06 or angular > 0.30:
                        raise ValueError(f"Unsettled cookie {index}: {linear}, {angular}")
            directory = output / "cases" / fixture["case_id"]
            saved = save_snapshot(env, obs, directory, fixture)
            save_image(directory / "triptych.png", rgb(obs))
            receipt = dict(
                **fixture, profile="basic", reset_metadata=metadata, renderer=renderer,
                counts=initial, validation=validation,
                snapshot_sha256=saved["state_sha256"],
                metadata_sha256=sha256(directory / "snapshot.json"),
                image=f"cases/{fixture['case_id']}/triptych.png")
        finally:
            env.close()
        restored, _, _ = restore_snapshot(plan, metadata, directory)
        restored.close()
        receipt["restore_verified"] = True
        write_json(directory / "receipt.json", receipt)
        receipts.append(receipt)
        print("BASIC_FIXTURE_VERIFIED", fixture["case_id"], initial, flush=True)
    write_json(output / "completion_audit.json", dict(
        passed=True, profile="basic", cases=receipts,
        plan_sha256=sha256(output / "plan.json"),
        evaluator_sha256=sha256(__file__),
        runtime_sha256=sha256(Path(__file__).with_name("skill_case_runtime.py"))))


def is_success(info):
    return bool(
        info.get("success") and not info.get("safety_reason")
        and info.get("cookies_in_target") == 10
        and info.get("cookies_in_source") == 70
        and info.get("success_hold_count", 0) >= 20)


def summarize(results, case_ids):
    return {
        case: dict(
            successes=sum(r["strict_success"] for r in results if r["case_id"] == case),
            completed=sum(r["completed"] for r in results if r["case_id"] == case),
            infrastructure_errors=sum(not r["completed"] for r in results if r["case_id"] == case),
        ) for case in case_ids
    }


def run_episode(plan, receipt, native, output, run_output, noise_seed):
    from roboloop_rl.capture import EpisodeCapture
    from roboloop_rl.runtime.collector import transition_row
    from roboloop_rl.runtime.process_env import ProcessEnv

    case_id = receipt["case_id"]
    directory = run_output / "episodes" / case_id / str(noise_seed)
    directory.mkdir(parents=True, exist_ok=False)
    fixture_dir = output / "cases" / case_id
    if sha256(fixture_dir / "snapshot.json") != receipt["metadata_sha256"]:
        raise ValueError("Fixture metadata changed")
    env = ProcessEnv(
        dict(plan=plan, metadata=receipt["reset_metadata"], directory=str(fixture_dir)),
        timeout_seconds=120, log_path=directory / "renderer.log",
        _factory="basic_skill_snapshot_env:make_snapshot_benchmark")
    capture = None
    steps = 0
    try:
        observation, _ = env.reset(
            seed=receipt["reset_metadata"]["scene_seed"],
            options=receipt["reset_metadata"]["reset_options"])
        renderer = env.verify_renderer()
        if renderer["renderer_cuda_initialized"]:
            raise ValueError("Renderer unexpectedly initialized CUDA")
        native.bind_env(env)
        native.reset(noise_seed)
        metadata = dict(
            run_id=plan["suite_id"], algorithm="frozen_control", split="frozen_control",
            scene_seed=receipt["reset_metadata"]["scene_seed"],
            policy_noise_seed=noise_seed, policy_version=native.receipt["sha256"],
            base_weight_sha256=native.receipt["sha256"],
            protocol_sha256=sha256(output / "plan.json"), task_instruction=TASK,
            reset_options=receipt["reset_metadata"]["reset_options"],
            randomization=env.randomization_metadata, fixture=receipt,
            profile="basic", history="cold native reset", training_eligible=False,
            renderer=renderer)
        capture = EpisodeCapture(directory / "trajectory", metadata)
        capture.begin(observation)
        print("EPISODE_START", case_id, noise_seed, flush=True)
        done = False
        info = {}
        while not done:
            decision_index = steps // 20
            proposal = native.sample(observation, (1600 - steps) / 1600, TASK)
            base = np.asarray(proposal["base_chunk"], dtype=np.float64)
            if base.shape != (20, 8) or not np.isfinite(base).all():
                raise ValueError("Native chunk contract changed")
            for left in base:
                action = np.r_[left, native.right_hold]
                observation, reward, terminated, truncated, info = env.step(action)
                steps += 1
                done = bool(terminated or truncated or info.get("safety_reason") or steps == 1600)
                row = transition_row(
                    env, info, action, left, np.zeros(8), reward, 0.0,
                    terminated, truncated, done, False, decision_index,
                    native.receipt["sha256"], steps)
                row["strict_success"] = is_success(info)
                capture.append(row, observation)
                if done:
                    break
            if steps % 200 == 0 or done:
                print("PROGRESS", case_id, noise_seed, steps,
                      info.get("cookies_in_target"), info.get("cookies_in_source"), flush=True)
        success = is_success(info)
        capture.finish(completed=True, outcome="strict_success" if success else "policy_failure")
        result = dict(
            case_id=case_id, task=receipt["task"], profile="basic",
            policy_noise_seed=noise_seed, completed=True, strict_success=success,
            steps=steps, native_decisions=native.calls,
            final_counts=dict(
                target=int(info["cookies_in_target"]), source=int(info["cookies_in_source"]),
                outside=80 - int(info["cookies_in_target"]) - int(info["cookies_in_source"]),
                success_hold=int(info.get("success_hold_count", 0)), native_success=success),
            safety_reason=info.get("safety_reason"),
            fixture_sha256=receipt["snapshot_sha256"],
            base_weight_sha256=native.receipt["sha256"],
            capture_path=str((directory / "trajectory").resolve()))
        write_json(directory / "result.json", result)
        print("EPISODE_DONE", json.dumps(result), flush=True)
        return result
    except BaseException as error:
        if capture is not None and not capture.closed:
            capture.finish(completed=False, outcome="infrastructure_error")
        write_json(directory / "error.json", dict(
            completed=False, case_id=case_id, policy_noise_seed=noise_seed,
            error=repr(error), steps=steps))
        raise
    finally:
        env.close()


def evaluate(output):
    import yaml
    from roboloop_rl.runtime.native import NativeAdapter

    plan = json.loads((output / "plan.json").read_text())
    audit = json.loads((output / "completion_audit.json").read_text())
    validate_runtime(plan)
    if not audit["passed"] or audit["plan_sha256"] != sha256(output / "plan.json"):
        raise ValueError("Basic fixture audit failed")
    preparation_code = ROOT / "storage/benchmarks/basic_skill_launch_support_20261109/evaluator_r1.py"
    if audit["evaluator_sha256"] != sha256(preparation_code):
        raise ValueError("Preparation evaluator provenance changed")
    if audit["runtime_sha256"] != sha256(Path(__file__).with_name("skill_case_runtime.py")):
        raise ValueError("Snapshot runtime changed after fixture audit")
    if plan != protocol() or len(audit["cases"]) != len(plan["fixtures"]):
        raise ValueError("Unexpected basic evaluation protocol")
    run_output = output / "evaluation_r2"
    run_output.mkdir(exist_ok=False)
    write_json(run_output / "execution_manifest.json", dict(
        reason="Use existing exec-isolated ProcessEnv; no fixture/scoring/protocol changes.",
        preparation_evaluator_sha256=sha256(preparation_code),
        evaluator_sha256=sha256(__file__),
        snapshot_worker_sha256=sha256(Path(__file__).with_name("basic_skill_snapshot_env.py")),
        fixture_audit_sha256=sha256(output / "completion_audit.json"),
        plan_sha256=sha256(output / "plan.json")))
    config_path = Path(plan["frozen_source"]) / (
        "rl/configs/jobs/ppo-fleet-lora-independent-dual-s20261107.yaml")
    config = yaml.safe_load(config_path.read_text())
    config.pop("lora", None)
    config.pop("initial_policy", None)
    config["task"]["profile"] = "basic"
    native = NativeAdapter(config, arm="frozen_control")
    if native.lora_modules:
        raise ValueError("Baseline must not install LoRA")
    before = native.expert_parameter_hash()
    frozen_before = native.frozen_parameter_hash()
    results = []
    for receipt in audit["cases"]:
        expected = next(f for f in plan["fixtures"] if f["case_id"] == receipt["case_id"])
        if any(receipt[key] != value for key, value in expected.items()):
            raise ValueError("Receipt differs from registered fixture")
        for seed in NOISE_SEEDS:
            results.append(run_episode(plan, receipt, native, output, run_output, seed))
            # Immutable progress receipts allow presentation without re-measuring.
            write_json(run_output / f"progress_{len(results):03d}.json", dict(
                completed_episodes=len(results), expected_episodes=len(audit["cases"]) * 3,
                results=results, per_case=summarize(results, [f["case_id"] for f in plan["fixtures"]])))
    unchanged = (native.expert_parameter_hash() == before
                 and native.frozen_parameter_hash() == frozen_before)
    if not unchanged or sha256(native.runtime_path / "model.safetensors") != native.receipt["sha256"]:
        raise ValueError("Baseline model changed during evaluation")
    write_json(run_output / "evaluation_complete.json", dict(
        passed=True, profile="basic", results=results,
        per_case=summarize(results, [f["case_id"] for f in plan["fixtures"]]),
        expected_episodes=len(audit["cases"]) * 3, model_unchanged=True,
        base_weight_sha256=native.receipt["sha256"], plan_sha256=sha256(output / "plan.json"),
        localization_alignment=None, grasp_lift_transport=None,
        rankings=None, composite_score=None))
    print("BASIC_SKILL_BASELINE_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.output)
    else:
        evaluate(args.output)


if __name__ == "__main__":
    main()
