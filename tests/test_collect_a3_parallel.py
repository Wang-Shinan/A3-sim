import importlib
from pathlib import Path
from subprocess import CompletedProcess

import pytest


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("collect_a3_parallel")


def test_short_collection_never_publishes_partial_shard(tmp_path, pipeline, monkeypatch):
    # The upstream collector exits zero when it runs out of attempts.
    def exhausted(command, **kwargs):
        root = Path(command[command.index("--root") + 1])
        root.mkdir()
        (root / "a3_episode_metadata.jsonl").write_text('{"seed": 10}\n')
        return CompletedProcess(command, 0)

    monkeypatch.setattr(pipeline.subprocess, "run", exhausted)
    with pytest.raises(RuntimeError, match="saved 1/2"):
        pipeline.collect_shard(("shard_00000", 10, 2, 4), run=tmp_path, env={}, lock_fd=0, videos=False)
    assert not (tmp_path / "shard_00000").exists()
    assert list(tmp_path.glob(".shard_00000-*/collect.log"))


def test_shard_cannot_accept_neighbour_seed(tmp_path, pipeline):
    (tmp_path / "attempts.jsonl").write_text('{"seed": 11, "success": true}\n')
    (tmp_path / "a3_episode_metadata.jsonl").write_text('{"seed": 11}\n')
    with pytest.raises(ValueError, match="seed plan"):
        pipeline.validate_seeds(tmp_path, 10, 1, 1)
