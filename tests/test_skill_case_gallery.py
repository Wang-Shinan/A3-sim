"""Skill-case gallery renderer checks; synthetic receipts only, no GPU."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/render_skill_cases_v1.py"
PLAN = REPO / "configs/eval/skill_cases_v1_20261109.json"


def _plan_sha():
    return hashlib.sha256(PLAN.read_bytes()).hexdigest()


def _make_output(tmp_path, cases=None, passed=True, plan_sha=None):
    out = tmp_path / "out"
    if cases is None:
        cases = [_receipt("demo_case", image="cases/demo_case/triptych.png",
                          metadata="cases/demo_case/snapshot.json",
                          state="cases/demo_case/state.npz")]
    for receipt in cases:
        state_path = out / receipt["state_file"]
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_bytes(b"synthetic-state")
        state_sha = hashlib.sha256(b"synthetic-state").hexdigest()
        receipt["snapshot_sha256"] = state_sha
        meta_path = out / receipt["metadata_file"]
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({"state_sha256": state_sha}))
        image_path = out / receipt["image"]
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"synthetic-png")
    audit = {"passed": passed,
             "plan_sha256": plan_sha if plan_sha is not None else _plan_sha(),
             "cases": cases}
    out.mkdir(exist_ok=True)
    (out / "completion_audit.json").write_text(json.dumps(audit))
    return out


def _receipt(case_id, image, metadata, state):
    return {
        "case_id": case_id, "source_id": "success",
        "task": "localization_alignment", "role": "challenge",
        "label": "合成用例", "variant": {"kind": "control"},
        "source_step": 0,
        "counts": {"target": 0, "source": 80, "outside": 0,
                   "success_hold": 0, "native_success": False},
        "renderer": {"vendor": "NVIDIA Corporation",
                     "renderer": "NVIDIA H20/PCIe/SSE2",
                     "version": "4.6.0 NVIDIA 535.216.01"},
        "replay_verified": True, "restore_verified": True,
        "image": image, "state_file": state, "metadata_file": metadata,
        "snapshot_sha256": "ab" * 32,
    }


def _run(plan, out):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--plan", str(plan), "--output", str(out)],
        capture_output=True, text=True)


def test_gallery_renders_null_board_and_case_fields(tmp_path):
    out = _make_output(tmp_path)
    result = _run(PLAN, out)
    assert result.returncode == 0, result.stderr
    board = json.loads((out / "leaderboard.json").read_text())
    assert len(board["rows"]) == 3
    for row in board["rows"]:
        assert len(row["tasks"]) == 6
        assert "color_replacement" in row["tasks"]
        assert "thickness_replacement" in row["tasks"]
        for cell in row["tasks"].values():
            assert cell == {"score": None, "status": "unmeasured"}
    assert board["rankings"] is None and board["composite_scores"] is None
    assert board["basic_profile"] == "uninitialized"
    html_text = (out / "index.html").read_text()
    assert "尚未运行模型" in html_text
    assert "待" in html_text  # pending calibration flags surface
    assert "demo_case" in html_text
    assert "triptych.png" in html_text and "state.npz" in html_text
    assert "snapshot.json" in html_text
    # Frozen plan copied verbatim.
    assert (out / "plan.json").read_bytes() == PLAN.read_bytes()


def test_deterministic_rerun(tmp_path):
    out1 = _make_output(tmp_path / "a")
    out2 = _make_output(tmp_path / "b")
    assert _run(PLAN, out1).returncode == 0
    assert _run(PLAN, out2).returncode == 0
    for name in ("index.html", "leaderboard.json", "plan.json"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()


def test_refusals(tmp_path):
    missing = tmp_path / "noaudit"
    missing.mkdir()
    result = _run(PLAN, missing)
    assert result.returncode != 0 and "audit" in result.stderr
    out = _make_output(tmp_path / "badpassed", passed=False)
    result = _run(PLAN, out)
    assert result.returncode != 0 and "not passed" in result.stderr
    out = _make_output(tmp_path / "badhash", plan_sha="0" * 64)
    result = _run(PLAN, out)
    assert result.returncode != 0 and "plan_sha256" in result.stderr
    out = _make_output(tmp_path / "missingfile")
    (out / "cases/demo_case/triptych.png").unlink()
    result = _run(PLAN, out)
    assert result.returncode != 0 and "missing file" in result.stderr
    # Tampered state file no longer matches snapshot_sha256.
    out = _make_output(tmp_path / "tampered_state")
    (out / "cases/demo_case/state.npz").write_bytes(b"tampered")
    result = _run(PLAN, out)
    assert result.returncode != 0 and "state file hash" in result.stderr
    # Tampered metadata state_sha256 is also refused.
    out = _make_output(tmp_path / "tampered_meta")
    meta = out / "cases/demo_case/snapshot.json"
    meta.write_text(json.dumps({"state_sha256": "0" * 64}))
    result = _run(PLAN, out)
    assert result.returncode != 0 and "state_sha256" in result.stderr


def test_pending_roles_and_variant_text(tmp_path):
    cases = [
        _receipt("scorer_ctrl", "cases/scorer_ctrl/triptych.png",
                 "cases/scorer_ctrl/snapshot.json", "cases/scorer_ctrl/state.npz"),
        _receipt("color_c", "cases/color_c/triptych.png",
                 "cases/color_c/snapshot.json", "cases/color_c/state.npz"),
        _receipt("size_c", "cases/size_c/triptych.png",
                 "cases/size_c/snapshot.json", "cases/size_c/state.npz"),
    ]
    cases[0]["role"] = "positive_scorer_control_not_model_challenge"
    cases[1]["variant"] = {"kind": "color", "color": "cocoa",
                           "rgba": [0.38, 0.18, 0.08, 1.0]}
    cases[1]["replay_verified"] = None
    cases[1]["color_validation"] = {"rgba_only": True}
    cases[2]["variant"] = {"kind": "thickness", "axis": 1, "factor": 0.85,
                           "fixed": ["mass", "friction", "layout_grid",
                                     "cameras", "colors"]}
    cases[2]["replay_verified"] = None
    cases[2]["size_validation"] = {"axis": 1, "factor": 0.85}
    out = _make_output(tmp_path, cases=cases)
    assert _run(PLAN, out).returncode == 0
    html_text = (out / "index.html").read_text()
    assert "不参与模型挑战" in html_text
    assert "RGBA" in html_text and "物理参数不变" in html_text
    assert "±15%" in html_text and "非图像缩放" in html_text
    assert "未重放（变体）" in html_text
    assert "历史标签（非本榜成绩）" in html_text
