# A3 position diagnosis and v2 regression audit (2026-11-18)

Plan: `/root/.claude/plans/tranquil-puzzling-flask.md`.

## Decision

- G0: FAIL. The stated insertion rule does not reproduce the plan's historical counts. Do not tune thresholds to force agreement.
- G4: none of the three proposed execution faults is supported by the saved evidence: LoRA is loaded, deployed snapshot identities are tracked, and resumed noise/gate schedules match executed steps.
- The cause of the policy-performance regression remains unestablished. G4 does not establish a collision mechanism or an optimizer-level cause.
- Stages 1-3 are NOT started because G0 failed. No new holdout scenes were used or frozen, no policy wrapper/reward/capture schema was changed, and no training, GPU rollout, or cloud API call was started.
- Existing dirty-worktree changes, vendor code, success criteria, and historical experiments are preserved.

## Evidence files

All new measurement evidence is under:

`/workspace/roboloop/storage/rl/a3_position_audit_20261118_g0_v1/`

- `episodes.csv`: one row per original six-modes basic episode.
- `summary.json`: definitions, thresholds, event details, trace SHA256 values, and G0 checks.
- `g4_audit.py` / `g4_audit.json`: CPU-only audit recipe and frozen artifact measurements.
- `g4_review.py` / `g4_verdict.json`: reviewed interpretation, additional source checks, and a CPU reproduction of the exit-monitor bug.

The original audit recipe/report are preserved, including their initial flags. Read `g4_verdict.json` for the reviewed conclusion. Its source-manifest comparator correction uses the already-captured byte SHA rather than a sorted JSON reserialization hash; no trajectory or score is rerun for this correction.

G0 summary SHA256:
`027530e18bd59bcece77b31dadd0833ab31cf4954e03180548f3ae96085727e4`

Diagnostic implementation SHA256:
`93189548789d6496fb69916a83c7d7bc9d4c1442fc837c8c7c253767affe61ab`

## G0: historical calibration, not fresh efficacy evidence

Input:
`storage/rl/ppo_s20261107_six_modes_20261101/runs/2x5-basic/diagnostics/41000..41019/trace.jsonl`.

The diagnostic uses each post-action target pose and the full inverse quaternion rotation. An insertion is a contiguous run with 3D EEF-to-target-origin distance below 90 mm and target-local EEF z below 26+2 mm. The 26 mm wall height comes from `vendor/a3/configs/cookie_batch.yaml`. There is no silent debounce or merging of threshold crossings.

The preserved strict result remains 14/20 successes and 176/200 final placements. All 14 successful episodes have two measured insertions. The six failed episodes are:

| Seed | Final Placed | Measured Insertions | Plan Table | Entry Steps (zero-based) |
| --- | ---: | ---: | ---: | --- |
| 41000 | 10 | 2 | not tabulated | 170, 411 |
| 41003 | 9 | 2 | not tabulated | 171, 409 |
| 41004 | 5 | 4 | 3 | 169, 414, 619, 628 |
| 41008 | 3 | 2 | 3 | 174, 418 |
| 41013 | 4 | 2 | 3 | 168, 405 |
| 41018 | 5 | 3 | 5 | 171, 768, 996 |

Thus the claim that every failed episode has at least three insertions is not reproduced. In particular, threshold recrossings are not automatically separate physical attempts, and retries that remain above the insertion height do not count as insertions under this rule. The event definition and historical analysis must be reconciled before G0 can be accepted; changing the metric after seeing outcomes is not evidence of policy improvement.

Other counters under the explicit schema-v1 definitions:

| Counter | Total |
| --- | ---: |
| Insertions | 43 |
| Gripper closure candidates | 43 |
| Geometric empty-grasp proxy | 0 |
| Target-count dip events during insertion/exit | 12 |
| Dips subsequently recovered | 12 |
| Unrecovered tracked dips | 0 |
| Final mask/height knocked-out proxy | 11 |

Closure candidates use applied opening <=0.30 after rearming at >=0.40. The first two closure candidates define batch1/batch2 grasp error; this does not certify a successful pickup. A live-cookie candidate has world z >=0.753 m, and an empty-grasp proxy is farther than 30 mm in XY from every such cookie. The original plan did not specify these closure/hysteresis/liveness details. Zero proxy events is NOT evidence that every grasp picked up cookies.

The knocked-out proxy counts final cookies in neither source nor target mask with target-local center z in [6,26] mm, without an XY restriction. The plan's "28-41 magnitude" has no specified aggregation/unit, so it is not treated as an executable numerical bound. Masks include release, settling, and contact conditions; target-count dips alone do not prove physical collisions or ejection.

## G4: v2 execution forensics

Audited package:
`/workspace/roboloop/storage/rl/ppo_fleet_lora_independent_dual_resume_v2_20261108/`.

Audited frozen source prefix:
`/workspace/roboloop/storage/rl/ppo_fleet_lora_independent_dual_resume_v2_20261108/source/`.

Source manifest byte SHA256:
`9c23619c8a1a6620c2c548d24257c9d611a431f2ec103a1a940233510f92e1a4`

Final policy identity:
`469a28397fcc53bdaff005ddc9e69ebdcc12f4f3f893fba8e11b057286f2e09e`

### LoRA is loaded

In the frozen source, `rl/src/roboloop_rl/runtime/worker.py:245-265` restores the trained checkpoint, verifies the final snapshot, calls `native.load_bundle`, and restores the residual actor and combo policy. `runtime/native.py:165-175,421-449` installs and loads the LoRA adapters. `roboloop_rl/lora.py:54-58` adds the adapter delta even in eval mode. `vendor/reki/reki/vlm/qwen3_5/inference.py:86,178,388-390` invokes the wrapped projection modules rather than bypassing their forward methods.

The final overlay exactly matches checkpoint LoRA tensors: 80 tensors, 1,187,840 parameters, all finite. All 40 B tensors are nonzero; all 80 tensors differ from the parent checkpoint. This rules out an absent/zero overlay in the saved deployment chain, not harmful learning or a LoRA/residual interaction.

### No untracked snapshot substitution found

The audit covers 128 training receipts (including two decision-only partial recoveries), all 200,000 training transition records, first/last decision tensors per receipt (256 sampled archives), and 62 deployed snapshots. Transition policy versions agree with their receipt throughout each captured prefix/episode; sampled decision versions and snapshot identities agree. It does not claim that every training decision binary was replayed.

`runtime/parallel.py:103-122` separately loads actor, gate, and LoRA. `parallel.py:467-483` reloads only at reset boundaries. Different collectors intentionally collect under different published versions; this tracked asynchronous diversity is not itself an accidental substitution. Its optimization effects are not tested here.

### Resume schedules agree with physical steps

`runtime/parallel.py:440-450` restores collector offsets, and `parallel.py:490-491` checks the local clock. `runtime/ppo_combo.py:112-119,282-292` preserves the collector clock on gate-only loads.

| Collector | Resumed Offset | Assigned/Final Steps | First Resumed Noise |
| --- | ---: | ---: | ---: |
| c0 | 70,994 | 100,000 | 1.4801199436 |
| c1 | 71,360 | 100,000 | 1.4728000164 |

All saved training noise/entropy records and gate budget/cooldown transitions match the registered schedules. The final combo clock is 200,000. The 32,000 final PPO transitions have noise 0.9, entropy 0, and gates consistent with threshold 0.5; there are 64 interventions across 1,600 decisions.

### Historical provenance and monitor defects

1. All 128 training capture metadata versions disagree with their receipt; the inspected resumed example retains `pristine`. `runtime/parallel.py:430-436` initializes that label, and `runtime/collector.py:165-169` persists it without replacing it from the learner. Use transition/decision/snapshot identities, not training `metadata.json` alone, to identify deployed weights. This is a recording defect, not evidence that the wrong weights executed.
2. All 128 receipt capture-manifest hashes differ from their final manifests. `runtime/collector.py:328-346` adds CFM links after receipt publication. Current transition/metadata hashes and decision links were checked, but the original receipt does not seal the final capture manifest. This is a provenance limitation; historical receipts were not rewritten.
3. The historical supervisor's "learner exited 0 without any gradient update" is a confirmed false failure. `runtime/parallel.py:819` passes `learner`, while `parallel.py:247-259` recognizes `learn` and otherwise reads the absent `episodes` field as zero. A CPU reproduction using saved progress (200,000 steps; 21,258 updates) returns the original error for `learner` and no error for `learn`. This explains the training-report failure, NOT the later completed policy evaluation's 0/20 result. No runtime fix is included in this diagnostic-only change.

### Performance interpretation

Saved v2 PPO final evaluation is 0/20, 29/200 placements; paired frozen control is 5/20, 122/200. Both use the medium profile. The earlier six-modes 14/20 result is basic, so comparing those two rates directly is not a controlled paired comparison. These are historical observations only, not new evidence of improvement. There is no LoRA-only/residual-only ablation to establish the cause of the regression.

## Validation and next gate

- `pytest tests/test_episode_diagnostics.py -q`: 12 passed.
- Ruff for the new core, CLI, and test files: passed.
- Large-trace G0 execution: completed, expected exit status 2 (failed calibration gate), with CSV/JSON evidence preserved.
- G4: CPU artifact checks and source-level exit-monitor reproduction completed; no simulator or GPU inference replay.
- G2's full RL suite, GPU smoke, signal-separability gate, G1 holdout evaluation/reproducibility, and G3 paired training comparison were not run because subsequent stages remain blocked by G0.

Re-run the diagnostic only into a NEW output directory:

```bash
/workspace/roboloop/.venv/bin/python /workspace/roboloop/scripts/diagnose_episode.py \
  /workspace/roboloop/storage/rl/ppo_s20261107_six_modes_20261101/runs/2x5-basic/diagnostics \
  --output /workspace/roboloop/storage/rl/a3_position_audit_next \
  --check-g0
```

Exit statuses: 0 = diagnostics written without a requested failed gate; 1 = invalid input/output; 2 = G0 expectations not met. Existing output directories are refused. No failure categories or strict scoring rules are relaxed. Before resuming stages 1-3, reconcile and freeze a justified event definition, then register untouched holdout seeds before producing any new policy result. Never reuse 38000-38019, 39000-39019, or 41000-41019 as fresh efficacy evidence.
