from roboloop.checkpoint_io import package_checkpoint, restore_checkpoint
from roboloop.common import sha256, write_json


def test_split_archive_round_trip_and_hashes(tmp_path):
    cp = tmp_path / "source"
    cp.mkdir()
    (cp / "model.safetensors").write_bytes(b"model" * 500)
    (cp / "reki_stats.safetensors").write_bytes(b"stats")
    (cp / "train_config.yaml").write_text("steps: 2000\n")
    write_json(cp / "training_state.json", dict(step=2000, epoch=0))
    write_json(cp / "reki_inference.json", dict(dataset="a3", state_dim=8, action_dim=8))
    write_json(cp / "verified.json", dict(sha256=sha256(cp / "model.safetensors")))
    package = tmp_path / "package"
    package_checkpoint(cp, package, part_mib=0.001)
    assert len(list(package.glob("*.part*"))) > 1
    receipt = restore_checkpoint(package / "checkpoint_manifest.json", tmp_path / "restored")
    assert receipt["step"] == 2000
    assert (tmp_path / "restored/model.safetensors").read_bytes() == (cp / "model.safetensors").read_bytes()
