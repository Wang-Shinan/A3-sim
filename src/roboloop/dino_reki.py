"""DINOv3 spatial readout and opt-in fusion with native REKI A3 inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import sha256

DINO_MODEL = "vit_small_patch16_dinov3"
DINO_SHA256 = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
CAMERAS = ("camera_top", "camera_wrist_left", "camera_wrist_right")
IMAGE_SIZE, PATCH_SIZE, DINO_DIM = 256, 16, 384
GRID = IMAGE_SIZE // PATCH_SIZE


class DinoEncoder(nn.Module):
    """Frozen ViT-S/16; only the spatial patch tokens leave this module."""

    def __init__(self, backbone: nn.Module, image_size: int = IMAGE_SIZE):
        super().__init__()
        if image_size < PATCH_SIZE or image_size % PATCH_SIZE:
            raise ValueError("DINO image size must be a multiple of the patch size")
        self.image_size = image_size
        self.grid = image_size // PATCH_SIZE
        self.backbone = backbone.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @classmethod
    def from_weights(cls, weights: Path, image_size: int = IMAGE_SIZE):
        from safetensors.torch import load_file
        from timm import create_model

        if sha256(weights) != DINO_SHA256:
            raise ValueError("DINOv3 ViT-S/16 weight SHA256 mismatch")
        backbone = create_model(DINO_MODEL, pretrained=False, img_size=image_size, num_classes=0)
        backbone.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
        return cls(backbone, image_size)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def encode_images(self, rgb: Tensor) -> Tensor:
        if rgb.ndim != 4 or rgb.shape[1:] != (self.image_size, self.image_size, 3):
            raise ValueError("Expected RGB [B, H, W, 3] at the configured DINO image size")
        if rgb.dtype != torch.uint8:
            raise TypeError("Expected uint8 RGB")
        pixels = rgb.permute(0, 3, 1, 2).to(self.mean).div(255)
        features = self.backbone.forward_features((pixels - self.mean) / self.std)
        patches = features[:, self.backbone.num_prefix_tokens:]
        if patches.shape != (rgb.shape[0], self.grid * self.grid, DINO_DIM):
            raise ValueError("Unexpected DINOv3 patch layout")
        return patches.reshape(rgb.shape[0], self.grid, self.grid, DINO_DIM)

    def forward(self, rgb: Tensor) -> Tensor:
        expected = (len(CAMERAS), self.image_size, self.image_size, 3)
        if rgb.ndim != 5 or rgb.shape[1:] != expected:
            raise ValueError("Expected RGB with three cameras in REKI order")
        patches = self.encode_images(rgb.flatten(0, 1))
        return patches.unflatten(0, rgb.shape[:2])


@dataclass(frozen=True)
class SpatialOutput:
    count_logits: Tensor
    presence_logits: Tensor
    xy_mm: Tensor


class SpatialHead(nn.Module):
    """RGB-only count and an unordered set of target-box-local cookie centers."""

    def __init__(self, max_objects: int = 16, hidden: int = 192):
        super().__init__()
        self.feature_proj = nn.Sequential(nn.LayerNorm(DINO_DIM), nn.Linear(DINO_DIM, hidden))
        self.camera = nn.Parameter(torch.zeros(1, len(CAMERAS), 1, 1, hidden))
        self.position = nn.Parameter(torch.empty(1, 1, GRID, GRID, hidden))
        self.query = nn.Parameter(torch.empty(1, max_objects + 1, hidden))
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.query, std=0.02)
        layer = nn.TransformerDecoderLayer(
            hidden, 6, hidden * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.decode = nn.TransformerDecoder(layer, 2, norm=nn.LayerNorm(hidden))
        self.count = nn.Linear(hidden, max_objects + 1)
        self.presence = nn.Linear(hidden, 1)
        self.center = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))
        self.register_buffer("half_box_mm", torch.tensor([65.0, 35.0]))

    def forward(self, patches: Tensor) -> SpatialOutput:
        if patches.ndim != 5 or patches.shape[1:] != (len(CAMERAS), GRID, GRID, DINO_DIM):
            raise ValueError("Expected a separate spatial grid per camera")
        memory = self.feature_proj(patches.to(self.feature_proj[1].weight)) + self.camera + self.position
        h = self.decode(self.query.expand(patches.shape[0], -1, -1), memory.flatten(1, 3))
        obj = h[:, 1:]
        return SpatialOutput(self.count(h[:, 0]), self.presence(obj).squeeze(-1), self.center(obj).tanh() * self.half_box_mm)


class PatchResidual(nn.Module):
    """Zero-initialized DINO-to-Qwen residual with Qwen's unchanged token geometry."""

    def __init__(self, qwen_dim: int):
        super().__init__()
        self.proj = nn.Linear(DINO_DIM, qwen_dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, patches: Tensor, grid_thw: Tensor, merge: int) -> Tensor:
        if patches.shape != (len(CAMERAS), GRID, GRID, DINO_DIM) or grid_thw.shape != (len(CAMERAS), 3):
            raise ValueError("DINO and Qwen must carry the same three-camera ordering")
        projected = []
        for patch, (t, h, w) in zip(patches, grid_thw.tolist(), strict=True):
            if t != 1 or min(h, w) < merge or h % merge or w % merge:
                raise ValueError("Expected one merge-aligned Qwen grid per camera")
            grid = F.adaptive_avg_pool2d(patch.permute(2, 0, 1), (h // merge, w // merge))
            projected.append(grid.flatten(1).T)
        return self.proj(torch.cat(projected).to(self.proj.weight))


@dataclass(frozen=True)
class SpatialPrediction:
    actions: np.ndarray
    spatial: SpatialOutput


class SpatialRekiVLA(nn.Module):
    """Stateful native REKI policy with a DINO branch. Use one instance per episode stream."""

    def __init__(self, reki, encoder: DinoEncoder, spatial_head: SpatialHead):
        super().__init__()
        if tuple(reki.spec.camera_keys) != CAMERAS or (
            reki.spec.state_dim, reki.spec.action_dim, reki.spec.prompt_fps, reki.spec.n_action_steps
        ) != (8, 8, 20, 20):
            raise ValueError("Expected a native REKI A3 20x8/20 Hz checkpoint")
        if reki.policy._compiled:
            raise ValueError("The first spatial prototype requires native eager REKI inference")
        self.reki = reki
        self.encoder = encoder.to(reki.device)
        self.spatial_head = spatial_head.to(reki.device)
        visual = reki.policy.model.vlm_with_expert.image_encoder
        self.adapter = PatchResidual(visual.config.out_hidden_size).to(reki.device)

    def reset(self):
        self.reki.reset()

    @torch.no_grad()
    def predict(self, images: dict[str, np.ndarray], state: np.ndarray, task: str, *, fuse: bool = False):
        self.reki._check_inputs(images, state)
        rgb = torch.from_numpy(np.stack([images[k] for k in CAMERAS])[None])
        patches = self.encoder(rgb)
        spatial = self.spatial_head(patches)
        if fuse:
            visual = self.reki.policy.model.vlm_with_expert.image_encoder

            def apply_residual(_mod, _args, kwargs, output):
                residual = self.adapter(patches[0], kwargs["grid_thw"], visual.spatial_merge_size)
                if output.pooler_output.shape != residual.shape:
                    raise ValueError("DINO residual does not match native Qwen image tokens")
                output.pooler_output = output.pooler_output + residual.to(output.pooler_output)
                return output

            handle = visual.register_forward_hook(apply_residual, with_kwargs=True)
            try:
                actions = self.reki.predict(images=images, state=state, task=task)
            finally:
                handle.remove()
        else:
            actions = self.reki.predict(images=images, state=state, task=task)
        if actions.shape != (20, 8) or not np.isfinite(actions).all():
            raise ValueError("Native REKI did not return finite 20x8 actions")
        return SpatialPrediction(actions, spatial)

INSPECTION_SIZE = 512
HEATMAP_STRIDE = 4


@dataclass(frozen=True)
class InspectionOutput:
    peak_logits: Tensor
    offsets: Tensor


class InspectionHead(nn.Module):
    """Pixel-anchored cookie and box-corner peaks from a dedicated RGB inspection view."""

    def __init__(self, channels: int = 48):
        super().__init__()
        self.patch = nn.Sequential(nn.LayerNorm(DINO_DIM), nn.Linear(DINO_DIM, channels))
        self.rgb_detail = nn.Conv2d(3 * HEATMAP_STRIDE**2, channels // 2, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(channels + channels // 2, channels, 3, padding=1),
            nn.GroupNorm(6, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(6, channels),
            nn.GELU(),
        )
        self.peaks = nn.Conv2d(channels, 5, 1)
        nn.init.constant_(self.peaks.bias, -2.2)
        self.offset = nn.Conv2d(channels, 10, 1)

    def forward(self, patches: Tensor, rgb: Tensor) -> InspectionOutput:
        n = INSPECTION_SIZE // PATCH_SIZE
        if patches.shape != (rgb.shape[0], n, n, DINO_DIM):
            raise ValueError("Expected one dense DINO inspection grid per image")
        if rgb.shape[1:] != (INSPECTION_SIZE, INSPECTION_SIZE, 3) or rgb.dtype != torch.uint8:
            raise ValueError("Expected one 512x512 uint8 RGB inspection view")
        x = self.patch(patches.to(self.patch[1].weight)).permute(0, 3, 1, 2)
        detail = F.pixel_unshuffle(rgb.permute(0, 3, 1, 2).to(x).div(127.5).sub(1), HEATMAP_STRIDE)
        x = F.interpolate(x, size=detail.shape[2:], mode="bilinear", align_corners=False)
        h = self.refine(torch.cat([x, self.rgb_detail(detail)], dim=1))
        return InspectionOutput(self.peaks(h), self.offset(h).unflatten(1, (5, 2)).sigmoid())


@dataclass(frozen=True)
class InspectionPrediction:
    actions: np.ndarray
    spatial: InspectionOutput


class InspectionRekiVLA(nn.Module):
    """REKI actions and a separate high-resolution DINO inspection readout."""

    def __init__(self, reki, encoder: DinoEncoder, head: InspectionHead):
        super().__init__()
        if tuple(reki.spec.camera_keys) != CAMERAS or (
            reki.spec.state_dim, reki.spec.action_dim, reki.spec.prompt_fps, reki.spec.n_action_steps
        ) != (8, 8, 20, 20):
            raise ValueError("Expected a native REKI A3 20x8/20 Hz checkpoint")
        if encoder.image_size != INSPECTION_SIZE:
            raise ValueError("Expected the high-resolution inspection encoder")
        self.reki = reki
        self.encoder = encoder.to(reki.device)
        self.head = head.to(reki.device)

    def reset(self):
        self.reki.reset()

    @torch.no_grad()
    def inspect(self, rgb: np.ndarray) -> InspectionOutput:
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)[None])
        return self.head(self.encoder.encode_images(tensor), tensor)

    @torch.no_grad()
    def predict(self, images: dict[str, np.ndarray], state: np.ndarray, task: str, *, inspection_rgb: np.ndarray):
        spatial = self.inspect(inspection_rgb)
        actions = self.reki.predict(images=images, state=state, task=task)
        if actions.shape != (20, 8) or not np.isfinite(actions).all():
            raise ValueError("Native REKI did not return finite 20x8 actions")
        return InspectionPrediction(actions, spatial)
