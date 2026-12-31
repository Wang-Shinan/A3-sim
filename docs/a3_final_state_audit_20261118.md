# A3 2x5 final-state calibration (2026-11-18)

The new `G0-final-state` calibration passes on the original six-modes 2x5-basic traces, seeds 41000-41019. This is separate from the original insertion-count gate, whose [FAIL remains on record](a3_position_audit_20261118.md). It neither establishes a process mechanism nor authorizes stages 1-3. No fresh rollout, training, cloud API call, success-rule change, or policy/reward/capture change was made.

## Frozen definition

The `final-state` subcommand of `scripts/diagnose_episode.py` classifies each of 80 cookie IDs from the final recorded post-action frame:

| Class | Condition |
| --- | --- |
| `in_slot` | Appears in `target_slot_occupancy` as a nonnegative cookie ID. |
| `in_bin_off_slot` | Target mask true but no assigned slot. |
| `lost` | Both source and target masks false. This means unassigned by masks, not necessarily physically lost or ejected. |
| `in_source` | Source mask true in the last frame, regardless of earlier frames. |

The four classes are mutually exclusive and exhaustive. The classifier does not introduce a position, grasp, or insertion threshold. It validates the masks, counts, slot membership and step order. The environment already applies geometric and state conditions in `vendor/a3/src/a3_dual_arm_sim/tasks/cookie_transfer.py:434-521,568-618`, including containment, tilt, settling, release, and one-to-one slot matching. An unmatched target cookie alone does not imply it has no eligible slot: more than one cookie can compete for a slot.

As a separate history field, `observed_source_mask_exit_ids` lists IDs with a true-to-false transition between sampled post-action frames. `final_in_source_after_observed_exit_ids` is the subset back in the source mask at the end. Neither field proves a physical pickup or observes motion between frames or before the first sample.

## Reproduced historical results

`G0-final-state` checks exact cohort membership, complete traces, exact slots with a 20-step hold, full slots in strict successes, and agreement with archived per-episode `result.json` files (steps, strict outcome, placement/source counts, profile, protocol and policy identity). All 20 input trace SHA256 values match the original G0, each final record matches its archived `success_diagnostics.json`, and all four classes were independently checked against the raw terminal records.

| Seed | Target count | `in_slot` | `in_bin_off_slot` | `lost` | `in_source` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 41000 | 10 | 9 | 1 | 0 | 70 |
| 41003 | 9 | 9 | 0 | 1 | 70 |
| 41004 | 5 | 5 | 0 | 0 | 75 |
| 41008 | 3 | 2 | 1 | 12 | 65 |
| 41013 | 4 | 4 | 0 | 6 | 70 |
| 41018 | 5 | 5 | 0 | 6 | 69 |
| All 20 episodes | 176 | 174 | 2 | 25 | 1399 |

All 14 strict successes have 10 `in_slot` and 70 `in_source`. The two unmatched target cookies are both ID 9 but belong to different episodes: 41000 and 41008. The 41004 trace has only IDs 0-4 with an observed source-mask exit; that does not by itself establish a failed second grasp.

## Terminal geometry, not a cause of motion

The geometry review uses the full inverse target rotation on each raw terminal frame and the archived slot centers and tolerances. This analysis is not part of the classification or pass rule.

- 41000 meets count and wall coverage but has vacant slot index 1 (zero-based) and no success hold. Positive-x cookies 5-8 are assigned to slots 3, 5, 7 and 9. Cookie 9 lies +5.819 mm in y from its nearest slot (index 9) and has no eligible slot at the existing +/-5 mm y tolerance. Pairing the five positive-x cookies and slots **by y rank**, rather than by nearest slot, gives y errors of +5.800, +5.830, +5.832, +5.834 and +5.819 mm. This is a roughly +5.8 mm shift of the row, not an isolated +6.33 mm offset of one cookie. The timing and cause of that shift are not inferred from the last frame.
- 41003 has the same final occupancy vector as 41000, but all nine target-mask cookies are assigned. ID 9 is in neither mask, and does not enter the environment slot matcher. Its final y is +22.410 mm in the target frame, +9.744 mm from the nearest slot in y. That geometry does not explain which target-mask condition failed or establish the same repair as 41000.
- Across the 176 final target-mask cookies, the absolute y difference to the nearest slot in target-local XY has median 1.199 mm, p90 2.905 mm, max 6.837 mm. The two values over 5 mm are in 41000 (+5.819 mm) and 41008 (+6.837 mm). Cookie 9 in 41003 is excluded by the target mask. This nearest-slot statistic is distinct from the rank-aligned error and the simulator's one-to-one assignment.

The earlier v2 PPO vs frozen-control comparison remains paired only within the medium profile (0/20 and 29/200 vs 5/20 and 122/200). It is not directly comparable to the basic 14/20 cohort. None of these reviewed outcomes is fresh efficacy evidence. A useful next offline check is to follow the 41000 row through release and settling to locate the onset of the y shift, and investigate the target-mask loss in 41003 separately before proposing a policy change.

## Artifacts and rerun

New artifacts: `storage/rl/a3_position_audit_20261118_g0_final_state_v1/`.

- `summary.json`: definitions, four counts and per-cookie ID lists, vacant slots, archived-score comparisons, and trace SHA256 values. SHA256 `c37fc90692a32300a8383386f77c34f321ec8ced1bf40a71dde4b3d98212494d`.
- `episodes.csv`: per-episode counts and flags. SHA256 `598563a8589c5432824fe2575a85d30a974aa12a11b552a33a4b690a80b489a2`.
- `final_state_review.json`: terminal-frame checks, geometry definitions and case details. SHA256 `c482b5abddfcafc0c33e328297d32052dac7c347d871ee284aedb7aa2489cbde`.

From the repo root, choose a new output directory:

```bash
.venv/bin/python scripts/diagnose_episode.py final-state \
  storage/rl/ppo_s20261107_six_modes_20261101/runs/2x5-basic/diagnostics \
  --check-calibration --output storage/rl/a3_position_audit_next_final_state
```

Without `--check-calibration` the subcommand reports the classes without judging the historical cohort. It accepts a trace or a directory of seed traces. The calibrated run exited 0; a failed calibration writes evidence and exits 2, and invalid inputs or an existing output directory exit 1. The process-event CLI and its original `--check-g0` remain unchanged. The existing and new diagnostic tests passed (20 tests total), as did Ruff for the changed Python files.
