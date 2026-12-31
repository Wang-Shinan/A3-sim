"""Checks for the lead-owned, immutable continuation transformation."""

import copy
import runpy

import numpy as np
import pytest
import torch

from roboloop.common import ROOT, read_json, sha256

PREPARE = runpy.run_path(str(ROOT / "rl/scripts/prepare_fleet_continuation.py"))


def test_continuation_allows_only_infrastructure_and_provenance_changes():
    parent = dict(experiment_id="old", purpose="train", output_root="/old",
                  resources=dict(collector_processes=2, monitor_interval_seconds=60),
                  ppo=dict(actor_lr=0.0003), reward=dict(frame_discount=0.9995),
                  budget=dict(training_env_steps_per_run=200000))
    current = copy.deepcopy(parent)
    current.update(experiment_id="new", purpose="continue", output_root="/new",
                   continuation=dict(parent_checkpoint="/old/checkpoint"))
    current["resources"].update(collector_environment_process=True, monitor_interval_seconds=5)
    PREPARE["check_config"](parent, current)
    for section, field, value in (
        ("ppo", "actor_lr", 0.0001), ("budget", "training_env_steps_per_run", 201120),
        ("reward", "frame_discount", 0.99), ("resources", "collector_processes", 1),
    ):
        changed = copy.deepcopy(current)
        changed[section][field] = value
        with pytest.raises(ValueError, match="non-allowlisted"):
            PREPARE["check_config"](parent, changed)


def test_state_fingerprint_preserves_tensor_optimizer_and_rng_bits():
    original = dict(weight=torch.tensor([0.125, -0.5], dtype=torch.bfloat16),
                    optimizer={0: dict(step=torch.tensor(10.), exp_avg=torch.tensor([0.2]))},
                    rng=np.array([0, 1, 2], dtype=np.uint32))
    require = PREPARE["state_digest"]
    cloned = copy.deepcopy(original)
    assert require(cloned) == require(original)
    cloned["optimizer"][0]["step"] += 1
    assert require(cloned) != require(original)
    cloned = copy.deepcopy(original)
    cloned["weight"] = cloned["weight"].float()
    assert require(cloned) != require(original)


def test_sampler_reconstruction_checks_cfm_and_burns_only_unarchived_actor_call():
    seed, previous, draws = 17, 3, 4
    actor = torch.Generator().manual_seed(seed + 1001)
    cfm = torch.Generator().manual_seed(seed + 2001)
    rows = []
    for index in range(previous + 2):
        torch.rand((1,), generator=actor)
        torch.randn((1, 8), generator=actor)
        noise = torch.zeros(draws, 20, 32, dtype=torch.bfloat16)
        noise[..., :8] = torch.randn(draws, 20, 8, generator=cfm)
        times = torch.rand(draws, generator=cfm)
        if index >= previous:
            rows.append(dict(noise=noise, times=times))
    torch.rand((1,), generator=actor)
    torch.randn((1, 8), generator=actor)
    actual = PREPARE["reconstruct_sampler_rng"](seed, previous, rows, draws)
    assert torch.equal(actual["generator"], actor.get_state())
    assert torch.equal(actual["cfm_generator"], cfm.get_state())
    assert actual["source_behavior_calls"] == 6 and actual["source_cfm_calls"] == 5
    rows[-1]["times"][0] += 0.1
    with pytest.raises(ValueError, match="private RNG cursor"):
        PREPARE["reconstruct_sampler_rng"](seed, previous, rows, draws)


def test_recovered_prefix_keeps_real_bootstrap_and_originals_immutable(tmp_path):
    archive, capture = tmp_path / "original_decisions", tmp_path / "original_capture"
    archive.mkdir()
    capture.mkdir()
    rows = [dict(n=20, terminal=False, collector_cut=False, chain_continues=True,
                 next_value=0.37, discount=0.9995**20, policy_version="behavior",
                 noise=torch.tensor([0.25]), times=torch.tensor([0.5]),
                 old_cfm=torch.tensor([0.125]), _decision_index=i)
            for i in range(2)]
    entries = []
    for i, row in enumerate(rows):
        path = archive / f"decision_{i:06d}.pt"
        torch.save(row, path)
        entries.append(dict(file=path.name, sha256=sha256(path), decision_index=i, n=20))
    (archive / "decisions.jsonl").write_text("{}\n")
    spec = dict(attempt="40090_original", completed_episodes=45, env_steps=40)
    name, receipt = PREPARE["recover_receipt"](
        tmp_path / "new", 0, spec, capture, archive, entries, rows)
    assert name.startswith("c0_e00045_") and receipt["env_steps"] == 40
    assert receipt["partial_recovery"] and receipt["never_a_completed_expert_episode"]
    assert not receipt["terminal"] and receipt["collector_cut"]
    derived = torch.load(receipt["decisions_dir"] + "/decision_000001.pt",
                         map_location="cpu", weights_only=False)
    assert not derived["chain_continues"] and not derived["terminal"]
    assert derived["collector_cut"] and derived["next_value"] == 0.37
    assert derived["discount"] == rows[-1]["discount"]
    for key in ("noise", "times", "old_cfm"):
        assert torch.equal(derived[key], rows[-1][key])
    assert rows[-1]["chain_continues"] and not rows[-1]["collector_cut"]
    for entry in entries:
        assert sha256(archive / entry["file"]) == entry["sha256"]
    manifest = read_json(derived["_capture_path"] + "/capture_manifest.json")
    assert not manifest["completed"] and not manifest["contains_rgb"]
    assert manifest["record_kind"] == "decision_only_recovery"
    assert not (capture / "capture_manifest.json").exists()
