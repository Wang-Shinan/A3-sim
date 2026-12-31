import importlib
import threading
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def feature_cache(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("dino_reki_feature_cache")


def test_cache_roundtrip_verifies_all_bf16_bits_and_the_input_identity(tmp_path, monkeypatch, feature_cache):
    monkeypatch.setattr(feature_cache, "ROWS_PER_BLOCK", 3)
    patches = torch.arange(20, dtype=torch.bfloat16).reshape(5, 2, 2)
    states = np.arange(15, dtype=np.float32).reshape(5, 3)
    actions = states + 1
    windows = [np.array([0, 1]), np.array([2]), np.array([3, 4])]
    example = np.zeros((2, 2, 3), dtype=np.uint8)
    path = tmp_path / "cache"
    feature_cache.save_replay(path, (patches, states, actions, windows, "test task", example),
                              "dataset-sha", 17.0, threading.Event())

    payload, manifest = feature_cache.load_replay(path, "cpu", patches.shape, "dataset-sha")
    torch.testing.assert_close(payload[0].view(torch.int16), patches.view(torch.int16), rtol=0, atol=0)
    np.testing.assert_array_equal(payload[1], states)
    np.testing.assert_array_equal(payload[2], actions)
    for window, reference in zip(payload[3], windows, strict=True):
        np.testing.assert_array_equal(window, reference)
    assert payload[4] == "test task"
    np.testing.assert_array_equal(payload[5], example)
    assert manifest["original_encode_seconds"] == 17.0

    with pytest.raises(ValueError, match="different input or layout"):
        feature_cache.load_replay(path, "cpu", patches.shape, "different-sha")
    with (path / "patches.bf16").open("r+b") as stream:
        value = stream.read(1)
        stream.seek(0)
        stream.write(bytes((value[0] ^ 1,)))
    with pytest.raises(ValueError, match="failed SHA256 readback"):
        feature_cache.load_replay(path, "cpu", patches.shape, "dataset-sha")
