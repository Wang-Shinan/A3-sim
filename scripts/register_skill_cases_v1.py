#!/usr/bin/env python3
"""Freeze explicitly selected historical cases, not a statistical test sample."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "storage/rl/ppo_fleet_lora_independent_dual_resume_v2_20261108"
RUN = PACKAGE / "runs/ppo-fleet-lora-resume-r1-s20261107"
PLAN = ROOT / "configs/eval/skill_cases_v1_20261109.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    sources = []
    definitions = [
        ("success", "frozen_control", 41003, True, 10, 70),
        ("failure", "ppo/seed20261107", 41003, False, 0, 80),
        ("underfill", "frozen_control", 41005, False, 5, 75),
        ("overfill", "frozen_control", 41019, False, 11, 69),
    ]
    for key, arm, seed, success, target, origin in definitions:
        result_path = RUN / arm / f"final/episodes/{seed}/result.json"
        result = json.loads(result_path.read_text())
        capture = Path(result["capture_path"])
        manifest = json.loads((capture / "capture_manifest.json").read_text())
        rows = [json.loads(line) for line in (capture / "transitions.jsonl").read_text().splitlines()]
        assert result["completed"] and result["strict_success"] == success
        assert manifest["completed"] and manifest["env_steps"] == len(rows)
        assert rows[-1]["cookies_in_target"] == target and rows[-1]["cookies_in_source"] == origin
        assert digest(capture / "metadata.json") == manifest["metadata_sha256"]
        assert digest(capture / "transitions.jsonl") == manifest["transitions_sha256"]
        sources.append(dict(
            source_id=key, result_path=str(result_path), result_sha256=digest(result_path),
            capture_path=str(capture), manifest_sha256=digest(capture / "capture_manifest.json"),
            source_outcome=dict(strict_success=success, target=target, source=origin),
            scene_seed=seed, steps=len(rows), policy_sha256=result["policy_version"]))
    fixtures = [
        dict(case_id="approach_control", source_id="success", step=0, task="localization_alignment",
             role="challenge", label="成功轨迹的原始接近初态", variant=dict(kind="control")),
        dict(case_id="grasp_candidate", source_id="success", step=100, task="grasp_lift_transport",
             role="candidate_needs_phase_annotation", label="成功轨迹第 100 步候选；尚不认定为正确夹取初态",
             variant=dict(kind="control")),
        dict(case_id="success_scorer_control", source_id="success", step=436, task="native_completion",
             role="positive_scorer_control_not_model_challenge", label="10/70 严格成功状态，仅作评分正对照",
             variant=dict(kind="control")),
        dict(case_id="failure_recovery", source_id="failure", step=1600, task="failure_recovery",
             role="challenge", label="失败轨迹终态 0/80；不擅自标注夹空或滑落", variant=dict(kind="control")),
        dict(case_id="quantity_underfill", source_id="underfill", step=1600, task="quantity_correction",
             role="challenge", label="真实少放初态 5/75", variant=dict(kind="control")),
        dict(case_id="quantity_overfill", source_id="overfill", step=1600, task="quantity_correction",
             role="challenge", label="真实多放初态 11/69", variant=dict(kind="control")),
    ]
    colors = {"cocoa": [0.38, 0.18, 0.08, 1.0], "matcha": [0.40, 0.60, 0.20, 1.0],
              "berry": [0.78, 0.30, 0.38, 1.0]}
    for color, rgba in colors.items():
        fixtures.append(dict(
            case_id=f"color_{color}", source_id="success", step=0, task="color_replacement",
            role="challenge", label=f"仅饼干颜色替换：{color}",
            variant=dict(kind="color", color=color, rgba=rgba)))
    for name, factor in (("thin", 0.85), ("thick", 1.15)):
        fixtures.append(dict(
            case_id=f"size_{name}", source_id="success", step=0, task="thickness_replacement",
            role="challenge", label=f"仅饼干厚度变化：{factor} 倍",
            variant=dict(kind="thickness", axis=1, factor=factor,
                         fixed=["width", "height", "mass", "friction", "layout_grid", "cameras", "colors"])))
    files = [
        "vendor/a3/src/a3_dual_arm_sim/sim/env.py",
        "vendor/a3/src/a3_dual_arm_sim/sim/egl_context.py",
        "vendor/a3/src/a3_dual_arm_sim/tasks/cookie_transfer.py",
        "vendor/a3/src/a3_dual_arm_sim/sim/object_builder.py",
        "vendor/a3/src/a3_dual_arm_sim/workflows/episode_execution.py",
        "vendor/a3/configs/cookie_batch.yaml",
    ]
    plan = dict(
        schema_version=1, suite_id="a3_skill_cases_v1_20261109",
        scope="开发案例库：从已检查的成功/失败轨迹选取，不是未见测试集，不用于宣称泛化成功率。",
        model_execution=False, model_scores=[], profile="medium",
        frozen_source=str(PACKAGE / "source"),
        source_manifest=str(PACKAGE / "manifest.json"), source_manifest_sha256=digest(PACKAGE / "manifest.json"),
        frozen_files={name: digest(PACKAGE / "source" / name) for name in files},
        rendering=dict(backend="egl", vendor="NVIDIA Corporation", renderer="NVIDIA H20/PCIe/SSE2",
                       driver="535.216.01", cameras=["front", "left_wrist", "right_wrist"],
                       image_shape=[256, 256, 3], control_hz=20,
                       gpu_uuid="GPU-00000000-0000-0000-0000-d00f94dbf62d"),
        validation=dict(replay_state="float32 observation state bitwise equal at every step",
                        replay_action="applied_action absolute tolerance 1e-12",
                        replay_counts="target/source/hold/safety match every step",
                        replay_rgb="bitwise equal at extracted control frames",
                        restore="MuJoCo integration state + task bookkeeping + model/reset recipe; verify rendered RGB",
                        variants="Color changes no physics; size rebuilds visual and collision geometry; no historical score inheritance."),
        scoring=dict(native_revision="frozen_prior_eval_exact_slots_released_20_step_hold",
                     stage_localization="pending geometric tolerance calibration",
                     stage_grasp="pending phase annotation and calibration",
                     challenge_budget_steps=1600, policy_history="cold reset from fixture, same for every model",
                     success="Use frozen environment native strict completion, no safety; target=10, source=70.",
                     reset_success_hold_on_new_challenge=True,
                     aggregation="Per task, per variant, paired case counts; no composite score; no result yet."),
        sources=sources, fixtures=fixtures)
    with PLAN.open("x") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(PLAN)


if __name__ == "__main__":
    main()
