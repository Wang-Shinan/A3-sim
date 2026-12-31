from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
nn = torch.nn

from PIL import Image  # noqa: E402

from roboloop.dino_reki import DinoEncoder  # noqa: E402
from roboloop.dino_reki_single_tower import (  # noqa: E402
    DinoImageProcessor,
    DinoVisionBridge,
    install_dino_vision,
)


class RampBackbone(nn.Module):
    num_prefix_tokens = 0

    def __init__(self):
        super().__init__()
        self.unused = nn.Parameter(torch.zeros(1))

    def forward_features(self, pixels):
        n = pixels.shape[0]
        return torch.arange(256, dtype=pixels.dtype).view(1, 256, 1).expand(n, 256, 384)


def test_image_processor_preserves_bytes_order_and_grid():
    processor = DinoImageProcessor(256, 2)
    pil = Image.fromarray(np.full((256, 256, 3), [0, 127, 255], dtype=np.uint8))
    chw = torch.full((3, 256, 256), 0, dtype=torch.uint8)
    chw[0], chw[2] = 255, 0
    chw[1] = 127
    out = processor([pil, chw])
    assert out["pixel_values"].dtype == torch.uint8
    assert out["pixel_values"].shape == (2, 256, 256, 3)
    assert out["pixel_values"][0, 0, 0].tolist() == [0, 127, 255]
    assert torch.equal(out["pixel_values"][1], chw.permute(1, 2, 0))
    assert out["image_grid_thw"].tolist() == [[1, 16, 16], [1, 16, 16]]
    with pytest.raises(ValueError, match="uint8"):
        processor([torch.zeros(256, 128, 3, dtype=torch.uint8)])


def test_bridge_projects_merged_patch_cells_and_only_projector_trains():
    encoder = DinoEncoder(RampBackbone())
    bridge = DinoVisionBridge(encoder, out_dim=1, merge_size=2)
    bridge.projector = nn.Linear(4 * 384, 1, bias=False)
    with torch.no_grad():
        weight = bridge.projector.weight
        weight.zero_()
        weight[0, 0], weight[0, 384], weight[0, 768], weight[0, 1152] = 1, 10, 100, 1000
    rgb = torch.zeros(1, 256, 256, 3, dtype=torch.uint8)
    thw = torch.tensor([[1, 16, 16]])
    out = bridge(rgb, grid_thw=thw)
    pooled = out.pooler_output
    assert pooled.shape == (64, 1) and pooled.dtype == torch.float32
    assert pooled[0, 0].item() == 18610 and pooled[1, 0].item() == 20832
    with pytest.raises(ValueError, match="placeholder grid"):
        bridge(rgb, grid_thw=torch.tensor([[1, 8, 8]]))
    with pytest.raises(ValueError, match="return_dict"):
        bridge(rgb, grid_thw=thw, return_dict=False)
    encoder.backbone.unused.grad = None
    bridge.projector.weight.grad = None
    pooled.sum().backward()
    assert bridge.projector.weight.grad is not None
    assert encoder.backbone.unused.grad is None
    assert not encoder.backbone.unused.requires_grad


class FakeNativeVisual(nn.Module):
    patch_size = 16
    spatial_merge_size = 2

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))


class FakeVWE(nn.Module):
    def __init__(self):
        super().__init__()
        self.mm_model = nn.Module()
        self.mm_model.visual = FakeNativeVisual()
        self.text_backbone = nn.Module()
        self.text_backbone.embed_tokens = nn.Embedding(8, 64).to(torch.bfloat16)

    @property
    def image_encoder(self):
        return self.mm_model.visual


def make_fake_reki(compiled=False):
    vwe = FakeVWE()
    policy = nn.Module()
    policy.model = nn.Module()
    policy.model.vlm_with_expert = vwe
    policy._compiled = compiled
    state = {"reset": 0}
    reki = SimpleNamespace(
        spec=SimpleNamespace(camera_keys=("camera_top", "camera_wrist_left", "camera_wrist_right"),
                             state_dim=8, action_dim=8, prompt_fps=20, n_action_steps=20),
        train_cfg=SimpleNamespace(image_size=256),
        policy=policy,
        preprocessor=SimpleNamespace(_fast_img="native", token_cache={"k": 1}),
        reset=lambda: state.__setitem__("reset", state["reset"] + 1),
    )
    return reki, state


def test_install_replaces_tower_freezes_rest_and_resets():
    reki, state = make_fake_reki()
    native = reki.policy.model.vlm_with_expert.mm_model.visual
    encoder = DinoEncoder(RampBackbone())
    vision = DinoVisionBridge(encoder, out_dim=64, merge_size=2)
    install_dino_vision(reki, vision)
    vwe = reki.policy.model.vlm_with_expert
    assert vwe.mm_model.visual is vision
    assert native not in list(reki.policy.modules())
    assert encoder.mean.dtype == torch.bfloat16
    assert vision.projector[-1].weight.dtype == torch.float32
    trainable = {id(p) for p in reki.policy.parameters() if p.requires_grad}
    trainable |= {id(p) for p in vision.encoder.parameters() if p.requires_grad}
    projector_params = {id(p) for p in vision.projector.parameters()}
    assert trainable == projector_params and all(p.requires_grad for p in vision.projector.parameters())
    assert reki.preprocessor.token_cache == {}
    assert isinstance(reki.preprocessor._fast_img, DinoImageProcessor)
    assert state["reset"] == 1


def test_install_rejects_compiled_before_mutation():
    reki, _ = make_fake_reki(compiled=True)
    vision = DinoVisionBridge(DinoEncoder(RampBackbone()), out_dim=64, merge_size=2)
    with pytest.raises(ValueError, match="eager"):
        install_dino_vision(reki, vision)
    assert isinstance(reki.policy.model.vlm_with_expert.mm_model.visual, FakeNativeVisual)
    assert reki.preprocessor._fast_img == "native"
