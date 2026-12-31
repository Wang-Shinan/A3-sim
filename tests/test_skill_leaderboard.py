"""Empty-leaderboard builder checks; no GPU, no simulator."""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/build_skill_leaderboard.py"
REGISTRY = REPO / "configs/eval/skill_benchmark_v1.json"


def _run(registry, output):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--registry", str(registry),
         "--output", str(output)],
        capture_output=True, text=True)


def test_empty_board_rows_and_null_cells(tmp_path):
    out = tmp_path / "board"
    result = _run(REGISTRY, out)
    assert result.returncode == 0, result.stderr
    registry = json.loads(REGISTRY.read_text())
    board = json.loads((out / "leaderboard.json").read_text())
    profiles = registry["environment"]["profiles"]
    tasks = registry["tasks"]
    models = registry["models"]
    assert len(board["rows"]) == len(models) * len(profiles)
    for row in board["rows"]:
        assert set(row["tasks"]) == {t["task_id"] for t in tasks}
        for cell in row["tasks"].values():
            assert cell == {"score": None, "status": "unmeasured"}
    assert board["rankings"] is None and board["composite_scores"] is None
    # Separate profiles: each model appears once per profile.
    per_model = {}
    for row in board["rows"]:
        per_model.setdefault(row["model_id"], set()).add(row["profile"])
    assert all(set(ps) == set(profiles) for ps in per_model.values())
    # Registry copied verbatim (sha-identical bytes).
    assert (out / "registry.json").read_bytes() == REGISTRY.read_bytes()


def test_deterministic_rebuild_and_html_nulls(tmp_path):
    out1, out2 = tmp_path / "a", tmp_path / "b"
    assert _run(REGISTRY, out1).returncode == 0
    assert _run(REGISTRY, out2).returncode == 0
    for name in ("leaderboard.json", "index.html", "registry.json"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()
    html_text = (out1 / "index.html").read_text()
    assert "— 未测" in html_text
    assert "待校准" in html_text
    assert "未登记额外数值阈值；判定见终止条件" in html_text
    assert "未启动仿真" in html_text
    registry = json.loads(REGISTRY.read_text())
    for task in registry["tasks"]:
        assert task["instruction"] in html_text
        assert task["primary_metric"] in html_text
    # No fabricated numbers in leaderboard cells.
    assert '"score": 0' not in (out1 / "leaderboard.json").read_text()


def test_non_empty_results_refused(tmp_path):
    registry = json.loads(REGISTRY.read_text())
    registry["results"] = [{"model_id": "x", "score": 1}]
    fake = tmp_path / "nonempty.json"
    fake.write_text(json.dumps(registry))
    result = _run(fake, tmp_path / "out")
    assert result.returncode != 0
    assert "non-empty" in result.stderr


def test_registry_file_semantics_unchanged(tmp_path):
    before = REGISTRY.read_bytes()
    assert _run(REGISTRY, tmp_path / "out").returncode == 0
    assert REGISTRY.read_bytes() == before


def test_missing_parent_and_registry_rejected(tmp_path):
    result = _run(tmp_path / "nope.json", tmp_path / "out")
    assert result.returncode != 0
    result = _run(REGISTRY, tmp_path / "missing" / "deep" / "out")
    assert result.returncode != 0
    assert "parent" in result.stderr
