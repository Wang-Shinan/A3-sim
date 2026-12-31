from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from roboloop.dino_reki import (  # noqa: E402
    CAMERAS,
    INSPECTION_SIZE,
    DinoEncoder,
    InspectionHead,
    PatchResidual,
    SpatialHead,
    SpatialRekiVLA,
)


class FakeBackbone(nn.Module):
    num_prefix_tokens = 5

    def forward_features(self, pixels):
        n = pixels.shape[0]
        # Deliberately different numbers in the prefix and first patch.
        return torch.arange(261, dtype=pixels.dtype).view(1, -1, 1).expand(n, 261, 384)


def test_dense_rgb_encoder_and_spatial_head():
    encoder = DinoEncoder(FakeBackbone()).train()
    rgb = torch.zeros(2, 3, 256, 256, 3, dtype=torch.uint8)
    x = encoder(rgb)
    assert x.shape == (2, 3, 16, 16, 384) and not encoder.backbone.training
    assert x[0, 0, 0, 0, 0].item() == 5 and x[0, 0, -1, -1, 0].item() == 260
    with pytest.raises(TypeError, match="uint8"):
        encoder(rgb.float())
    output = SpatialHead(hidden=24)(x)
    assert output.count_logits.shape == (2, 17)
    assert output.presence_logits.shape == (2, 16) and output.xy_mm.shape == (2, 16, 2)
    assert torch.isfinite(output.xy_mm).all()


def test_residual_preserves_native_camera_and_grid_order():
    residual = PatchResidual(4)
    patches = torch.zeros(3, 16, 16, 384)
    patches[0, :8, :8, 0] = 1
    patches[1, :8, :8, 0] = 2
    patches[2, :8, :8, 0] = 3
    thw = torch.tensor([[1, 4, 4]] * 3)
    assert not residual(patches, thw, 2).any()
    with torch.no_grad():
        residual.proj.weight[0, 0] = 1
    got = residual(patches, thw, 2)
    assert got[:, 0].tolist() == [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]
    with pytest.raises(ValueError, match="merge-aligned"):
        residual(patches, torch.tensor([[1, 3, 4]] * 3), 2)


class FakeVisual(nn.Module):
    config = SimpleNamespace(out_hidden_size=4)
    spatial_merge_size = 2

    def forward(self, *, grid_thw):
        return SimpleNamespace(pooler_output=torch.ones(12, 4))


class FakeReki:
    device = "cpu"
    spec = SimpleNamespace(camera_keys=CAMERAS, state_dim=8, action_dim=8, prompt_fps=20, n_action_steps=20)

    def __init__(self):
        self.visual = FakeVisual()
        flow = SimpleNamespace(vlm_with_expert=SimpleNamespace(image_encoder=self.visual))
        self.policy = SimpleNamespace(model=flow, _compiled=False)

    def _check_inputs(self, images, state):
        assert set(images) == set(CAMERAS) and state.shape == (8,)

    def predict(self, **_):
        x = self.visual(grid_thw=torch.tensor([[1, 4, 4]] * 3)).pooler_output
        return np.full((20, 8), x.mean().item(), dtype=np.float32)


def test_fusion_is_opt_in_zero_safe_and_scoped_to_one_call():
    reki = FakeReki()
    model = SpatialRekiVLA(reki, DinoEncoder(FakeBackbone()), SpatialHead(hidden=24))
    images = {k: np.zeros((256, 256, 3), dtype=np.uint8) for k in reversed(CAMERAS)}
    state = np.zeros(8, dtype=np.float32)
    base = model.predict(images, state, "pick cookies")
    np.testing.assert_array_equal(base.actions, model.predict(images, state, "pick cookies", fuse=True).actions)
    with torch.no_grad():
        model.adapter.proj.weight[0, 0] = 1
    assert (model.predict(images, state, "pick cookies", fuse=True).actions > base.actions).all()
    np.testing.assert_array_equal(base.actions, model.predict(images, state, "pick cookies").actions)
    assert not reki.visual._forward_hooks


def test_inspection_head_preserves_pixel_grid_and_uses_both_inputs():
    torch.manual_seed(0)
    model = InspectionHead(channels=12)
    rgb = torch.zeros(1, INSPECTION_SIZE, INSPECTION_SIZE, 3, dtype=torch.uint8)
    patches = torch.zeros(1, 32, 32, 384)
    result = model(patches, rgb)
    assert result.peak_logits.shape == (1, 5, 128, 128)
    assert result.offsets.shape == (1, 5, 2, 128, 128)
    assert not torch.equal(result.peak_logits, model(torch.randn_like(patches), rgb).peak_logits)
    rgb[:, 64:80, 64:80] = 255
    assert not torch.equal(result.peak_logits, model(patches, rgb).peak_logits)
