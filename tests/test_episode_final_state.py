import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from roboloop.episode_final_state import classify_final_state_rows

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnose_episode.py"


def frame(step, *, target=(), unassigned=(), assignments=None, success=False, safety=None):
    slots = [-1] * 10
    for slot, cookie in (assignments or {}).items():
        slots[slot] = cookie
    source = [i not in target and i not in unassigned for i in range(80)]
    return {
        "step": step,
        "after": {
            "cookies_in_source_mask": source, "cookies_in_source": sum(source),
            "cookies_in_target_mask": [i in target for i in range(80)], "cookies_in_target": len(target),
            "target_slot_occupancy": slots, "success": success, "safety_reason": safety,
            "success_criterion": "exact_slots", "required_success_hold_steps": 20,
        },
    }


def test_terminal_partition_is_not_motion_history_or_geometric_loss():
    rows = [
        frame(0, unassigned=(5,)),
        frame(1, target=(0, 1), unassigned=(2, 4, 5), assignments={3: 0}),
        frame(2, target=(0, 1), unassigned=(2, 5), assignments={3: 0}),
    ]
    result = classify_final_state_rows(rows)
    assert [result[k] for k in ("in_slot", "in_bin_off_slot", "lost", "in_source")] == [1, 1, 2, 76]
    ids = result["cookie_ids_by_state"]
    assert ids["in_slot"] == [0]
    assert ids["in_bin_off_slot"] == [1]
    assert ids["lost"] == [2, 5]
    assert sorted(cookie for category in ids.values() for cookie in category) == list(range(80))
    assert result["observed_source_mask_exit_ids"] == [0, 1, 2, 4]
    assert result["final_in_source_after_observed_exit_ids"] == [4]
    assert result["vacant_slot_indices"] == [0, 1, 2, 4, 5, 6, 7, 8, 9]
    assert result["final_step"] == 2 and not result["trace_complete"]


@pytest.mark.parametrize("damage, error", [
    ("overlap", "masks overlap"),
    ("mask_count", "disagrees with its mask"),
    ("duplicate_slot_id", "distinct target cookies"),
    ("non_target_slot_id", "distinct target cookies"),
    ("bool_slot_id", "valid target slot indices"),
    ("step_gap", "contiguous zero-based step"),
])
def test_inconsistent_trace_fields_are_rejected(damage, error):
    row = frame(0, target=(0,), assignments={0: 0})
    after = row["after"]
    if damage == "overlap":
        after["cookies_in_source_mask"][0] = True
        after["cookies_in_source"] = 80
    elif damage == "mask_count":
        after["cookies_in_target"] = 0
    elif damage == "duplicate_slot_id":
        after["target_slot_occupancy"][1] = 0
    elif damage == "non_target_slot_id":
        after["target_slot_occupancy"][0] = 1
    elif damage == "bool_slot_id":
        after["target_slot_occupancy"][0] = False
    else:
        row["step"] = 1
    with pytest.raises(ValueError, match=error):
        classify_final_state_rows([row])


def test_cli_calibration_uses_archived_scores_and_never_overwrites(tmp_path):
    traces = tmp_path / "diagnostics"
    archived = tmp_path / "episodes"
    for seed in range(41000, 41020):
        success = seed < 41014
        placed = 10 if success else 6
        row = frame(0, target=tuple(range(placed)), assignments={i: i for i in range(placed)},
                    success=success, safety=None if success else "fixture_safety_stop")
        trace = traces / str(seed) / "trace.jsonl"
        trace.parent.mkdir(parents=True)
        trace.write_text(json.dumps(row) + "\n")
        result = archived / str(seed) / "result.json"
        result.parent.mkdir(parents=True)
        result.write_text(json.dumps({
            "seed": seed, "completed": True, "strict_success": success, "final_placed": placed, "steps": 1,
            "score": {"cookies_in_source": 80 - placed, "randomization": {"profile": "basic"}},
            "cell": {"key": "2x5-basic"},
            "policy_version": "902ad524b2e1ddd81dc5e787bf14f684d69eed68a5b459d8d3e076a6eed27ddc",
            "protocol_sha256": "28fe1be4520768158765aa39f5238d2644947c45f69f4025ee7ba0bdb1f38e37",
        }))
    command = [sys.executable, str(SCRIPT), "final-state", str(traces), "--check-calibration", "--output"]
    output = tmp_path / "calibration"
    result = subprocess.run([*command, str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "summary.json").read_bytes())
    assert report["kind"] == "a3_2x5_final_state"
    assert report["g0_final_state"]["passed"] and not report["g0_final_state"]["authorizes_downstream_phases"]
    assert "g0" not in report
    assert report["episodes"][0]["trace_sha256"] == hashlib.sha256(
        (traces / "41000/trace.jsonl").read_bytes()
    ).hexdigest()
    with (output / "episodes.csv").open(newline="") as stream:
        assert [r["in_slot"] for r in csv.DictReader(stream)] == ["10"] * 14 + ["6"] * 6

    snapshot = {p.name: p.read_bytes() for p in output.iterdir()}
    result = subprocess.run([*command, str(output)], capture_output=True, text=True)
    assert result.returncode == 1
    assert snapshot == {p.name: p.read_bytes() for p in output.iterdir()}

    path = archived / "41000/result.json"
    score = json.loads(path.read_bytes())
    score["steps"] = 2
    path.write_text(json.dumps(score))
    failed_output = tmp_path / "failed_calibration"
    result = subprocess.run([*command, str(failed_output)], capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    gate = json.loads((failed_output / "summary.json").read_bytes())["g0_final_state"]
    assert not gate["passed"] and gate["checks"]["historical_totals"]
    assert gate["archived_scores"]["41000"]["mismatches"]["steps"] == {"expected": 1, "observed": 2}
