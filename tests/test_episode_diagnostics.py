import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from roboloop.episode_diagnostics import check_g0, diagnose_rows, diagnose_trace, target_local

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnose_episode.py"


def frame(step, *, eef=(0.12, 0.0, 0.82), opening=1.0, placed=0):
    positions = [[0.2, 0.3, 0.7685] for _ in range(80)]
    for i in range(placed):
        positions[i] = [i * 0.001, 0.0, 0.7685]
    return {
        "step": step,
        "observation_before": {"observation.state": [0.0] * 7 + [1.0] + [0.0] * 8},
        "applied_action": [0.0] * 7 + [opening] + [0.0] * 8,
        "after": {
            "eef_positions": [list(eef), [0.0, -0.2, 0.9]],
            "target_position": [0.0, 0.0, 0.75],
            "target_quaternion": [1.0, 0.0, 0.0, 0.0],
            "cookie_positions": positions,
            "cookies_in_source_mask": [False] * placed + [True] * (80 - placed),
            "cookies_in_target_mask": [True] * placed + [False] * (80 - placed),
            "cookies_in_source": 80 - placed,
            "cookies_in_target": placed,
            "target_slot_occupancy": list(range(placed)) + [-1] * (10 - placed),
            "success": False,
            "safety_reason": None,
        },
    }


def test_target_local_uses_rotation_and_translation():
    q = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    assert target_local([1.0, 2.028, 3.025], [1.0, 2.0, 3.0], q) == pytest.approx([0.028, 0.0, 0.025])
    tilted = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]
    assert target_local([0.0, -0.025, 0.0], [0.0, 0.0, 0.0], tilted) == pytest.approx([0.0, 0.0, 0.025])


def test_height_boundary_runs_are_not_silently_merged():
    rows = [frame(0), frame(1, eef=(0.028, 0.0, 0.7779)),
            frame(2, eef=(0.028, 0.0, 0.7781)), frame(3, eef=(0.028, 0.0, 0.7779))]
    result = diagnose_rows(rows, seed=1)
    assert result["insertion_count"] == 2
    assert result["insertion_steps"] == [1, 3]
    assert result["insertions"] == pytest.approx([28.0, 28.0])
    assert result["gripper_open_at_insert"] == [1.0, 1.0]
    assert not result["trace_complete"]


def test_distance_is_three_dimensional_and_target_local():
    row = frame(0, eef=(0.089, 0.0, 0.777))
    assert diagnose_rows([row])["insertion_count"] == 0
    row["after"]["target_quaternion"] = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    row["after"]["eef_positions"][0] = [0.0, 0.028, 0.775]
    assert diagnose_rows([row])["insertions"] == pytest.approx([28.0])


def test_grasp_hysteresis_and_geometric_empty_proxy():
    openings = [0.5, 0.299, 0.31, 0.29, 0.4, 0.299]
    rows = [frame(i, eef=(0.2, 0.3, 0.77), opening=g) for i, g in enumerate(openings)]
    rows[-1]["after"]["eef_positions"][0] = [0.5, 0.5, 0.77]
    result = diagnose_rows(rows)
    assert result["grasp_count"] == 2
    assert [g["step"] for g in result["grasp_events"]] == [1, 5]
    assert result["batch1_grasp_err_mm"] == 0.0
    assert result["batch2_grasp_err_mm"] == pytest.approx(math.hypot(0.3, 0.2) * 1000)
    assert result["empty_grasps"] == 1


def test_jostle_recovers_after_exit_and_tracks_unrecovered_dip():
    rows = [frame(0, placed=5), frame(1, eef=(0.0, 0.0, 0.775), placed=2),
            frame(2, eef=(0.0, 0.0, 0.775), placed=3), frame(3, placed=5),
            frame(4, eef=(0.0, 0.0, 0.775), placed=4)]
    result = diagnose_rows(rows)
    assert (result["jostle_events"], result["jostle_recovered"], result["jostle_unrecovered"]) == (2, 1, 1)
    assert result["jostle_event_details"][0]["recovered_step"] == 3
    assert result["jostle_event_details"][0]["minimum_count"] == 2
    assert result["jostle_event_details"][1]["recovered_step"] is None


def test_knocked_out_height_proxy_does_not_count_airborne_cookies():
    row = frame(0, placed=1)
    after = row["after"]
    after["cookies_in_source_mask"][1:3] = [False, False]
    after["cookies_in_source"] -= 2
    after["cookie_positions"][1] = [0.04, 0.0, 0.768]
    after["cookie_positions"][2] = [0.04, 0.0, 0.80]
    result = diagnose_rows([row])
    assert result["knocked_out"] == 1
    assert result["knocked_out_ids"] == [1]
    assert result["unassigned_final"] == 2
    assert result["slot_occupancy_matches"] == 1


@pytest.mark.parametrize("damage", ["nonfinite", "mask_count", "step_gap", "missing_geometry"])
def test_malformed_traces_fail_instead_of_emitting_plausible_numbers(damage):
    row = frame(0)
    if damage == "nonfinite":
        row["after"]["cookie_positions"][0][0] = float("nan")
    elif damage == "mask_count":
        row["after"]["cookies_in_source"] -= 1
    elif damage == "step_gap":
        row["step"] = 1
    else:
        del row["after"]["target_position"]
    with pytest.raises((ValueError, KeyError)):
        diagnose_rows([row])
    with pytest.raises(ValueError, match="empty"):
        diagnose_rows([])


def test_gate_rejects_the_plan_counterexample_without_changing_definitions():
    failures = {41000, 41003, 41004, 41008, 41013, 41018}
    episodes = [dict(seed=s, strict_success=s not in failures,
                     insertion_count=(5 if s == 41018 else 3) if s in failures else 2,
                     trace_complete=True, knocked_out=0) for s in range(41000, 41020)]
    assert check_g0(episodes)["passed"]
    episodes[0]["insertion_count"] = 2
    result = check_g0(episodes)
    assert not result["passed"]
    assert not result["checks"]["every_failure_has_at_least_three_insertions"]
    assert result["failure_counts"]["41000"] == 2


def test_cli_writes_hashed_csv_json_and_refuses_overwrite(tmp_path):
    source = tmp_path / "41000"
    source.mkdir()
    trace = source / "trace.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in [frame(0), frame(1, opening=0.29)]))
    before = trace.read_bytes()
    out = tmp_path / "report"
    command = [sys.executable, str(SCRIPT), str(trace), "--output", str(out), "--check-g0"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    report = json.loads((out / "summary.json").read_text())
    assert report["schema_version"] == 1 and not report["g0"]["passed"]
    assert report["episodes"][0]["trace_sha256"] == hashlib.sha256(before).hexdigest()
    with (out / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["seed"] == "41000"
    assert trace.read_bytes() == before
    snapshot = {p.name: p.read_bytes() for p in out.iterdir()}
    rerun = subprocess.run(command, capture_output=True, text=True)
    assert rerun.returncode == 1
    assert snapshot == {p.name: p.read_bytes() for p in out.iterdir()}
    assert diagnose_trace(trace, seed=41000)["trace_sha256"] == hashlib.sha256(before).hexdigest()
