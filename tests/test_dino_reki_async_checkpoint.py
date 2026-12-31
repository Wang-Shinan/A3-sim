import random
import threading

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from roboloop.common import read_json, sha256
from scripts import dino_reki_async_io as async_io


def update(model, optimizer, scheduler):
    optimizer.zero_grad(set_to_none=True)
    model(torch.tensor([[1.0, 2.0]])).square().mean().backward()
    optimizer.step()
    scheduler.step()


def test_snapshot_is_complete_and_independent_of_following_update(tmp_path, monkeypatch):
    expert = torch.nn.Linear(2, 1)
    projector = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=0.02)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    update(expert, optimizer, scheduler)
    expected_weights = async_io.cpu_copy(expert.state_dict())
    expected_optimizer = async_io.cpu_copy(optimizer.state_dict())
    entered, release = threading.Event(), threading.Event()
    publish = async_io.publish_checkpoint

    def delayed_publish(*args):
        entered.set()
        assert release.wait(timeout=10)
        publish(*args)

    monkeypatch.setattr(async_io, "publish_checkpoint", delayed_publish)
    path = tmp_path / "checkpoint-31000"
    with async_io.CheckpointPublisher(tmp_path, "original-plan", "trial-job", 20280, "new-source") as saver:
        saver.submit(31000, projector, expert, optimizer, scheduler)
        try:
            assert entered.wait(timeout=10)
            assert saver.busy.is_set()
            assert not path.exists()
            draws = [torch.rand(1).item(), random.random(), np.random.random()]
            update(expert, optimizer, scheduler)
            saver.check()
            assert not path.exists()
        finally:
            release.set()

    state = torch.load(path / "optimizer_state.pt", map_location="cpu", weights_only=True)
    assert state["next_cumulative_step"] == 31001
    assert state["scheduler"]["last_epoch"] == 1
    for key, value in load_file(path / "expert.safetensors").items():
        torch.testing.assert_close(value, expected_weights[key], rtol=0, atol=0)
        assert not torch.equal(value, expert.state_dict()[key])
    for key, values in expected_optimizer["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(state["optimizer"]["state"][key][name], value, rtol=0, atol=0)
    async_io.restore_rng(state)
    assert draws == [torch.rand(1).item(), random.random(), np.random.random()]
    receipt = read_json(path / "training_state.json")
    assert receipt["plan_sha256"] == "original-plan"
    assert receipt["continuation_manifest_sha256"] == "new-source"
    assert all(sha256(path / name) == verify["sha256"] for name, verify in receipt["files"].items())


def test_failed_cfs_readback_never_publishes_the_checkpoint(tmp_path, monkeypatch):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    monkeypatch.setattr(async_io, "sha256", lambda _: "corrupted")
    with pytest.raises(OSError, match="CFS readback differs"):
        with async_io.CheckpointPublisher(tmp_path, "plan", "worker", 20280, "source") as saver:
            saver.submit(31000, model, model, optimizer, scheduler)
    assert not (tmp_path / "checkpoint-31000").exists()
