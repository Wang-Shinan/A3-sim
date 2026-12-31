import pytest

from roboloop.artifacts import preserve_checkpoint, verify_files
from roboloop.common import sha256, write_json
from roboloop.training import require_full_resume


def checkpoint(root):
    root.mkdir(parents=True)
    (root / "model.safetensors").write_bytes(b"weights-for-file-contract-test")
    (root / "reki_stats.safetensors").write_bytes(b"stats")
    (root / "train_config.yaml").write_text("steps: 2000\n")
    write_json(root / "training_state.json", dict(step=2000, epoch=0))
    write_json(root / "reki_inference.json", dict(dataset="a3", state_dim=8, action_dim=8))
    write_json(root / "verified.json", dict(sha256=sha256(root / "model.safetensors")))
    return root


def test_permanent_weight_snapshot_survives_optimizer_pruning(tmp_path):
    source = checkpoint(tmp_path / "run/checkpoint-2000")
    (source / "optimizer.bin").write_bytes(b"optimizer")
    dest = preserve_checkpoint(source, tmp_path / "permanent", 2000)
    assert not (dest / "optimizer.bin").exists()
    (source / "optimizer.bin").unlink()
    assert (dest / "model.safetensors").read_bytes() == b"weights-for-file-contract-test"
    assert preserve_checkpoint(source, tmp_path / "permanent", 2500) is None
    assert preserve_checkpoint(source, tmp_path / "permanent", 2000) == dest


def test_weight_only_checkpoint_is_not_silently_treated_as_resume(tmp_path):
    source = checkpoint(tmp_path / "step2000")
    with pytest.raises(ValueError):
        require_full_resume(source)
    (source / "optimizer.bin").write_bytes(b"optimizer")
    (source / "scheduler.bin").write_bytes(b"scheduler")
    (source / "random_states_0.pkl").write_bytes(b"rng")
    assert require_full_resume(source) == 2000


def test_artifact_sha_is_checked(tmp_path):
    p = tmp_path / "config.json"
    p.write_text("{}")
    manifest = [dict(name=p.name, size=p.stat().st_size, sha256=sha256(p))]
    verify_files(tmp_path, manifest)
    p.write_text("[]")
    with pytest.raises(ValueError, match="SHA256"):
        verify_files(tmp_path, manifest)


def test_process_lock_excludes_duplicate_runs_and_releases(tmp_path):
    from roboloop.common import process_lock

    lock = tmp_path / "run.lock"
    with process_lock(lock):
        with pytest.raises(OSError):
            with process_lock(lock):
                pytest.fail("A second run acquired the same lock")
    with process_lock(lock):
        pass
