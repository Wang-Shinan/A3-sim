"""Read-only measurements of privileged A3 traces, not policy inputs or scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SCHEMA_VERSION = 1
THRESHOLDS = {
    "insertion_radius_m": 0.090,
    "target_wall_height_m": 0.026,
    "insertion_height_margin_m": 0.002,
    "target_floor_top_m": 0.006,
    "grasp_close_fraction": 0.30,
    "grasp_rearm_fraction": 0.40,
    "empty_grasp_distance_m": 0.030,
    "live_cookie_min_world_z_m": 0.753,
}
DEFINITIONS = {
    "coordinates": "Inverse target quaternion (w,x,y,z), using each post-action target pose.",
    "insertions": (
        "Contiguous runs with 3D eef-to-target-origin distance < 90 mm and target-local "
        "eef z < 26+2 mm. One entry per run; no debounce or merging."
    ),
    "grasps": (
        "Applied left gripper crosses <=0.30 after being >=0.40; initially armed from "
        "observation_before state[7]. Distances use the same post-action eef/cookies/masks. "
        "Batch 1/2 mean the first/second closure, not a claim of a successful pickup."
    ),
    "empty_grasps": (
        "Closure >30 mm in XY from every cookie with world z >=0.753 m, or no such cookie. "
        "This is a geometric proxy, not a contact-based grasp outcome."
    ),
    "jostle_events": (
        "A target-count decrease while inside or on exit opens a dip at the prior count. "
        "Further decreases coalesce until recovery to that count, including after exit. "
        "Count masks also depend on release/speed; a dip is not proof of collision."
    ),
    "knocked_out": (
        "Final cookies in neither mask whose target-local center z lies in [6,26] mm; "
        "no XY filter. A mask/height proxy, not proof of physical ejection."
    ),
    "slot_occupancy_matches": "Number of nonnegative final target_slot_occupancy entries.",
    "evidence_scope": "Historical diagnostic calibration only; not fresh policy-efficacy evidence.",
}


def _vector(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{label} must contain {size} values")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value):
        raise ValueError(f"{label} must contain finite numbers")
    return value


def target_local(position, origin, quaternion):
    """Transform a world point with the full target rotation, including tilt."""
    _vector(position, 3, "position")
    _vector(origin, 3, "target_position")
    _vector(quaternion, 4, "target_quaternion")
    norm = math.sqrt(sum(x * x for x in quaternion))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("Target quaternion must be normalized")
    w, x, y, z = (v / norm for v in quaternion)
    dx, dy, dz = (a - b for a, b in zip(position, origin))
    return (
        (1 - 2 * (y * y + z * z)) * dx + 2 * (x * y + w * z) * dy + 2 * (x * z - w * y) * dz,
        2 * (x * y - w * z) * dx + (1 - 2 * (x * x + z * z)) * dy + 2 * (y * z + w * x) * dz,
        2 * (x * z + w * y) * dx + 2 * (y * z - w * x) * dy + (1 - 2 * (x * x + y * y)) * dz,
    )


def _frame(row, expected_step):
    if type(row.get("step")) is not int or row["step"] != expected_step:
        raise ValueError(f"Expected contiguous zero-based step {expected_step}")
    after = row["after"]
    positions = after["cookie_positions"]
    if not isinstance(positions, list) or not positions:
        raise ValueError("cookie_positions must be nonempty")
    for position in positions:
        _vector(position, 3, "cookie_position")
    for key, count in (("cookies_in_source_mask", "cookies_in_source"),
                       ("cookies_in_target_mask", "cookies_in_target")):
        mask = after[key]
        if len(mask) != len(positions) or any(type(x) is not bool for x in mask):
            raise ValueError(f"{key} must align with cookie_positions and contain booleans")
        if type(after[count]) is not int or sum(mask) != after[count]:
            raise ValueError(f"{count} disagrees with its mask")
    if any(s and t for s, t in zip(after["cookies_in_source_mask"], after["cookies_in_target_mask"])):
        raise ValueError("Source and target masks overlap")
    slots = after["target_slot_occupancy"]
    if len(slots) != 10 or any(type(x) is not int or x < -1 or x >= len(positions) for x in slots):
        raise ValueError("Expected ten valid target slot indices")
    occupied = [i for i in slots if i >= 0]
    if len(set(occupied)) != len(occupied) or any(not after["cookies_in_target_mask"][i] for i in occupied):
        raise ValueError("Occupied slots must name distinct target cookies")
    if type(after["success"]) is not bool:
        raise ValueError("success must be a boolean")
    _vector(row["applied_action"], 16, "applied_action")
    _vector(row["observation_before"]["observation.state"], 16, "observation.state")
    _vector(after["eef_positions"][0], 3, "left eef")
    return after


def diagnose_rows(rows, *, seed=None):
    """Measure one ordered trace without retaining its large contact records."""
    insertions, grasps, dips = [], [], []
    previous_count = 0
    previous_inside = False
    active_dip = None
    armed = False
    peak = steps = 0
    for index, row in enumerate(rows):
        after = _frame(row, index)
        steps += 1
        if index == 0:
            armed = row["observation_before"]["observation.state"][7] >= THRESHOLDS["grasp_rearm_fraction"]
        eef = after["eef_positions"][0]
        local = target_local(eef, after["target_position"], after["target_quaternion"])
        inside = (
            math.sqrt(sum(x * x for x in local)) < THRESHOLDS["insertion_radius_m"]
            and local[2] < THRESHOLDS["target_wall_height_m"] + THRESHOLDS["insertion_height_margin_m"]
        )
        opening = row["applied_action"][7]
        if inside and not previous_inside:
            insertions.append(dict(step=index, end_step=index, local_eef_mm=[x * 1000 for x in local],
                                   gripper_open=opening))
        if inside:
            insertions[-1]["end_step"] = index
        count = after["cookies_in_target"]
        if active_dip is not None:
            active_dip["minimum_count"] = min(active_dip["minimum_count"], count)
            if count >= active_dip["baseline_count"]:
                active_dip["recovered_step"] = index
                active_dip = None
        if active_dip is None and (inside or previous_inside) and count < previous_count:
            active_dip = dict(step=index, baseline_count=previous_count, minimum_count=count,
                              recovered_step=None, insertion_index=len(insertions) - 1)
            dips.append(active_dip)
        if opening >= THRESHOLDS["grasp_rearm_fraction"]:
            armed = True
        elif armed and opening <= THRESHOLDS["grasp_close_fraction"]:
            positions = after["cookie_positions"]
            distances = [math.hypot(eef[0] - p[0], eef[1] - p[1]) for p in positions]
            source = [d for d, m in zip(distances, after["cookies_in_source_mask"]) if m]
            live = [d for d, p in zip(distances, positions)
                    if p[2] >= THRESHOLDS["live_cookie_min_world_z_m"]]
            nearest_source = min(source) if source else None
            nearest_live = min(live) if live else None
            grasps.append(dict(step=index, eef_world_m=list(eef), gripper_open=opening,
                               source_error_mm=None if nearest_source is None else nearest_source * 1000,
                               live_error_mm=None if nearest_live is None else nearest_live * 1000,
                               empty=nearest_live is None or nearest_live > THRESHOLDS["empty_grasp_distance_m"]))
            armed = False
        previous_inside, previous_count = inside, count
        peak = max(peak, count)
    if not steps:
        raise ValueError("Cannot diagnose an empty trace")
    unassigned, knocked_out = [], []
    for i, (position, source, target) in enumerate(zip(
        after["cookie_positions"], after["cookies_in_source_mask"], after["cookies_in_target_mask"]
    )):
        if not (source or target):
            unassigned.append(i)
            z = target_local(position, after["target_position"], after["target_quaternion"])[2]
            if THRESHOLDS["target_floor_top_m"] <= z <= THRESHOLDS["target_wall_height_m"]:
                knocked_out.append(i)
    success = (
        after["success"] and after["cookies_in_target"] == 10 and after["cookies_in_source"] == 70
        and not after.get("safety_reason")
    )
    return dict(
        seed=seed, steps=steps, strict_success=bool(success),
        trace_complete=bool(success or after.get("safety_reason") or steps == 1600),
        final_placed=after["cookies_in_target"], peak_placed=peak,
        safety_reason=after.get("safety_reason"),
        insertions=[event["local_eef_mm"][0] for event in insertions],
        insertion_count=len(insertions), insertion_steps=[event["step"] for event in insertions],
        batch1_grasp_err_mm=grasps[0]["source_error_mm"] if grasps else None,
        batch2_grasp_err_mm=grasps[1]["source_error_mm"] if len(grasps) > 1 else None,
        grasp_count=len(grasps), empty_grasps=sum(g["empty"] for g in grasps),
        jostle_events=len(dips), jostle_recovered=sum(d["recovered_step"] is not None for d in dips),
        jostle_unrecovered=sum(d["recovered_step"] is None for d in dips),
        knocked_out=len(knocked_out), knocked_out_ids=knocked_out, unassigned_final=len(unassigned),
        gripper_open_at_insert=[event["gripper_open"] for event in insertions],
        slot_occupancy_final=list(after["target_slot_occupancy"]),
        slot_occupancy_matches=sum(i >= 0 for i in after["target_slot_occupancy"]),
        insertion_events=insertions, grasp_events=grasps, jostle_event_details=dips,
    )


def diagnose_trace(path, *, seed=None):
    path = Path(path).resolve()
    digest = hashlib.sha256()

    def rows(stream):
        for line in stream:
            digest.update(line)
            yield json.loads(line)

    with path.open("rb") as stream:
        result = diagnose_rows(rows(stream), seed=seed)
    result.update(trace_path=str(path), trace_sha256=digest.hexdigest())
    return result


def check_g0(episodes):
    """Check the plan's historical expectations, never fit thresholds to them."""
    expected = {41001: 2, 41002: 2, 41007: 2, 41012: 2, 41019: 2,
                41004: 3, 41013: 3, 41008: 3, 41018: 5}
    by_seed = {e["seed"]: e for e in episodes}
    mismatches = [
        dict(seed=seed, expected=count, observed=by_seed[seed]["insertion_count"] if seed in by_seed else None)
        for seed, count in expected.items()
        if seed not in by_seed or by_seed[seed]["insertion_count"] != count
    ]
    successes = [e for e in episodes if e["strict_success"]]
    failures = [e for e in episodes if not e["strict_success"]]
    checks = dict(
        exact_20_seeds=len(episodes) == 20 and set(by_seed) == set(range(41000, 41020)),
        traces_complete=all(e["trace_complete"] for e in episodes),
        outcomes_14_success_6_failure=len(successes) == 14 and len(failures) == 6,
        table_insertion_counts_match=not mismatches,
        every_success_has_two_insertions=bool(successes) and all(e["insertion_count"] == 2 for e in successes),
        every_failure_has_at_least_three_insertions=bool(failures)
        and all(e["insertion_count"] >= 3 for e in failures),
    )
    return dict(
        passed=all(checks.values()), checks=checks, table_mismatches=mismatches,
        failure_counts={str(e["seed"]): e["insertion_count"] for e in failures},
        knocked_out_total=sum(e["knocked_out"] for e in episodes),
        knocked_out_reference="Plan says '28-41 magnitude' without an aggregation/unit; not an executable bound.",
        downstream_training_allowed=False,
    )


def write_diagnostics(traces, output, *, g0=False):
    """Create fresh evidence files; never modify source traces or old reports."""
    paths = sorted(Path(traces).glob("*/trace.jsonl")) if Path(traces).is_dir() else [Path(traces)]
    if not paths or any(not p.is_file() or p.name != "trace.jsonl" for p in paths):
        raise ValueError("Expected trace.jsonl or a diagnostics directory containing */trace.jsonl")
    episodes = []
    for path in paths:
        label = path.parent.name.removeprefix("seed_")
        episodes.append(diagnose_trace(path, seed=int(label) if label.isdigit() else label))
    if len({e["seed"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate episode seeds")
    report = dict(
        schema_version=SCHEMA_VERSION, thresholds=THRESHOLDS, definitions=DEFINITIONS,
        diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        aggregate=dict(
            episodes=len(episodes), strict_successes=sum(e["strict_success"] for e in episodes),
            final_placed=sum(e["final_placed"] for e in episodes),
            insertions=sum(e["insertion_count"] for e in episodes),
            grasps=sum(e["grasp_count"] for e in episodes),
            empty_grasps=sum(e["empty_grasps"] for e in episodes),
            jostle_events=sum(e["jostle_events"] for e in episodes),
            jostle_recovered=sum(e["jostle_recovered"] for e in episodes),
            jostle_unrecovered=sum(e["jostle_unrecovered"] for e in episodes),
            knocked_out=sum(e["knocked_out"] for e in episodes),
        ),
        episodes=episodes,
    )
    if g0:
        report["g0"] = check_g0(episodes)
    output = Path(output)
    if not output.parent.is_dir():
        raise ValueError("Output parent directory must already exist")
    output.mkdir(exist_ok=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    excluded = {"insertion_events", "grasp_events", "jostle_event_details"}
    fields = [k for k in episodes[0] if k not in excluded]
    with (output / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for episode in episodes:
            writer.writerow({k: json.dumps(episode[k]) if isinstance(episode[k], (list, dict))
                             else episode[k] for k in fields})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, help="trace.jsonl or diagnostics directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--check-g0", action="store_true", help="Check historical six-modes expectations")
    args = parser.parse_args(argv)
    try:
        report = write_diagnostics(args.traces, args.output, g0=args.check_g0)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        parser.exit(1, f"diagnosis failed: {exc}\n")
    print(json.dumps({k: v for k, v in report.items() if k in ("aggregate", "g0")}, indent=2))
    return 2 if args.check_g0 and not report["g0"]["passed"] else 0
