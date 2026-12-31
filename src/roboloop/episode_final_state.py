"""Read-only final-state classification for A3 2x5 traces."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

COOKIE_COUNT = 80
SLOT_COUNT = 10
MAX_STEPS = 1600
STATES = ("in_slot", "in_bin_off_slot", "lost", "in_source")
DEFINITIONS = {
    "in_slot": "Cookie ID appears in the final environment slot assignment.",
    "in_bin_off_slot": "Final target mask is true, but the cookie has no assigned slot.",
    "lost": "Both final masks are false; not proof of physical loss or ejection.",
    "in_source": "Final source mask is true; may include cookies that left and returned.",
    "observed_source_mask_exit_ids": (
        "Source mask changed from true to false between adjacent recorded post-action frames. "
        "The reset frame and motion between samples are not observed."
    ),
    "final_in_source_after_observed_exit_ids": "Observed source mask exit, but in_source at the end.",
}


def _frame_fields(row, step):
    if not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] != step:
        raise ValueError(f"Expected contiguous zero-based step {step}")
    after = row["after"]
    masks = []
    for location in ("source", "target"):
        count = f"cookies_in_{location}"
        key = f"{count}_mask"
        mask = after[key]
        if not isinstance(mask, list) or len(mask) != COOKIE_COUNT or any(type(m) is not bool for m in mask):
            raise ValueError(f"{key} must contain {COOKIE_COUNT} booleans at step {step}")
        if type(after[count]) is not int or after[count] != sum(mask):
            raise ValueError(f"{count} disagrees with its mask at step {step}")
        masks.append(mask)
    source, target = masks
    if any(s and t for s, t in zip(source, target)):
        raise ValueError(f"Source and target masks overlap at step {step}")
    slots = after["target_slot_occupancy"]
    if not isinstance(slots, list) or len(slots) != SLOT_COUNT or any(
        type(i) is not int or not -1 <= i < COOKIE_COUNT for i in slots
    ):
        raise ValueError(f"Expected {SLOT_COUNT} valid target slot indices at step {step}")
    occupied = [i for i in slots if i >= 0]
    if len(set(occupied)) != len(occupied) or any(not target[i] for i in occupied):
        raise ValueError(f"Occupied slots must name distinct target cookies at step {step}")
    return after, source, target, slots


def classify_final_state_rows(rows, *, seed=None):
    """Partition cookie IDs from the last frame; use earlier frames only for mask history."""
    previous_source = None
    observed_exits = set()
    steps = 0
    for step, row in enumerate(rows):
        after, source, target, slots = _frame_fields(row, step)
        if previous_source is not None:
            observed_exits.update(i for i, (prev, curr) in enumerate(zip(previous_source, source))
                                  if prev and not curr)
        previous_source = source
        steps = step + 1
    if not steps:
        raise ValueError("Cannot classify an empty trace")

    occupied = {i for i in slots if i >= 0}
    ids = dict(
        in_slot=sorted(occupied),
        in_bin_off_slot=[i for i, t in enumerate(target) if t and i not in occupied],
        lost=[i for i, (s, t) in enumerate(zip(source, target)) if not s and not t],
        in_source=[i for i, s in enumerate(source) if s],
    )
    conditions = {key: after.get(key) for key in (
        "success_criterion", "target_touches_all_walls", "count_fill", "exact_2x5_fill",
        "success_hold_count", "required_success_hold_steps", "unmet_success_conditions",
    )}
    env_success = after["success"]
    if type(env_success) is not bool:
        raise ValueError("Final success must be a boolean")
    safety = after.get("safety_reason")
    placed, remaining = after["cookies_in_target"], after["cookies_in_source"]
    strict = env_success and placed == SLOT_COUNT and remaining == COOKIE_COUNT - SLOT_COUNT and not safety
    return dict(
        seed=seed, steps=steps, final_step=steps - 1, strict_success=strict,
        trace_complete=steps <= MAX_STEPS and bool(strict or safety or steps == MAX_STEPS),
        final_placed=placed, final_source=remaining, safety_reason=safety,
        **{state: len(ids[state]) for state in STATES},
        cookie_ids_by_state=ids, slot_occupancy_final=slots,
        vacant_slot_indices=[i for i, cookie in enumerate(slots) if cookie < 0],
        final_conditions=conditions, observed_source_mask_exit_ids=sorted(observed_exits),
        final_in_source_after_observed_exit_ids=sorted(observed_exits.intersection(ids["in_source"])),
    )


def classify_final_state_trace(path):
    path = Path(path).resolve()
    label = path.parent.name.removeprefix("seed_")
    seed = int(label) if label.isdecimal() else label
    digest = hashlib.sha256()

    def rows(stream):
        for line in stream:
            digest.update(line)
            yield json.loads(line)

    with path.open("rb") as stream:
        episode = classify_final_state_rows(rows(stream), seed=seed)
    return dict(episode, trace_path=str(path), trace_sha256=digest.hexdigest())


def _archived_score_check(episode):
    trace = Path(episode["trace_path"])
    if trace.parent.parent.name != "diagnostics":
        return dict(error="Expected <run>/diagnostics/<seed>/trace.jsonl")
    path = trace.parents[2] / "episodes" / str(episode["seed"]) / "result.json"
    if not path.is_file():
        return dict(path=str(path), error="Missing archived score")
    raw = path.read_bytes()
    record = json.loads(raw)
    score = record["score"]
    expected = {
        "seed": episode["seed"], "completed": True, "strict_success": episode["strict_success"],
        "final_placed": episode["final_placed"], "steps": episode["steps"],
        "score.cookies_in_source": episode["final_source"],
        "score.randomization.profile": "basic", "cell.key": "2x5-basic",
        "protocol_sha256": "28fe1be4520768158765aa39f5238d2644947c45f69f4025ee7ba0bdb1f38e37",
        "policy_version": "902ad524b2e1ddd81dc5e787bf14f684d69eed68a5b459d8d3e076a6eed27ddc",
    }
    observed = {
        **{key: record.get(key) for key in expected if "." not in key},
        "score.cookies_in_source": score.get("cookies_in_source"),
        "score.randomization.profile": score["randomization"].get("profile"),
        "cell.key": record["cell"].get("key"),
    }
    mismatches = {
        key: dict(expected=value, observed=observed[key])
        for key, value in expected.items()
        if type(observed[key]) is not type(value) or observed[key] != value
    }
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), mismatches=mismatches)


def check_historical_calibration(episodes):
    """Validate the original basic cohort against its recorded per-episode scores."""
    archived = {str(e["seed"]): _archived_score_check(e) for e in episodes}
    checks = dict(
        exact_20_seeds=len(episodes) == 20 and {e["seed"] for e in episodes} == set(range(41000, 41020)),
        traces_complete=all(e["trace_complete"] for e in episodes),
        exact_slots_with_20_step_hold=all(
            e["final_conditions"]["success_criterion"] == "exact_slots"
            and e["final_conditions"]["required_success_hold_steps"] == 20 for e in episodes
        ),
        strict_successes_have_full_slots=all(not e["strict_success"] or e["in_slot"] == SLOT_COUNT
                                             for e in episodes),
        archived_scores_match=all(not (a.get("mismatches") or a.get("error")) for a in archived.values()),
        historical_totals=sum(e["strict_success"] for e in episodes) == 14
        and sum(e["final_placed"] for e in episodes) == 176,
    )
    return dict(passed=all(checks.values()), checks=checks, archived_scores=archived,
                calibration_only=True, authorizes_downstream_phases=False)


def write_final_state_diagnostics(traces, output, *, check_calibration=False):
    traces, output = Path(traces), Path(output)
    if not output.parent.is_dir():
        raise ValueError("Output parent directory must already exist")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    paths = sorted(traces.glob("*/trace.jsonl")) if traces.is_dir() else [traces]
    if not paths or any(not p.is_file() or p.name != "trace.jsonl" for p in paths):
        raise ValueError("Expected trace.jsonl or a diagnostics directory containing */trace.jsonl")
    episodes = []
    for path in paths:
        try:
            episodes.append(classify_final_state_trace(path))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if len({e["seed"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate episode seeds")
    report = dict(
        kind="a3_2x5_final_state", schema_version=1, definitions=DEFINITIONS,
        diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        aggregate=dict(
            episodes=len(episodes), strict_successes=sum(e["strict_success"] for e in episodes),
            final_placed=sum(e["final_placed"] for e in episodes),
            **{state: sum(e[state] for e in episodes) for state in STATES},
        ),
        episodes=episodes,
    )
    if check_calibration:
        report["g0_final_state"] = check_historical_calibration(episodes)
    output.mkdir(exist_ok=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fields = [field for field in episodes[0] if field not in {"cookie_ids_by_state", "final_conditions"}]
    with (output / "episodes.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for episode in episodes:
            writer.writerow({k: json.dumps(episode[k]) if isinstance(episode[k], list) else episode[k]
                             for k in fields})
    return report
