"""DINOv3 as the sole visual tower for eager REKI on A3."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from transformers.modeling_outputs import BaseModelOutputWithPooling

from .dino_reki import CAMERAS, DINO_DIM, IMAGE_SIZE, PATCH_SIZE, DinoEncoder


class DinoImageProcessor:
    """Keep the original Qwen placeholder geometry but pack unnormalized RGB."""

    def __init__(self, image_size: int, merge_size: int):
        self.image_size = image_size
        self.merge_size = merge_size
        self.grid = image_size // PATCH_SIZE
        if merge_size < 1 or image_size % (PATCH_SIZE * merge_size) or not self.grid:
            raise ValueError("Expected a merge-aligned square A3 image size")

    def __call__(self, images: list[Image.Image | Tensor]) -> dict[str, Tensor]:
        if not images:
            raise ValueError("Expected at least one A3 camera image")
        pixels = []
        for image in images:
            if isinstance(image, Image.Image):
                rgb = torch.from_numpy(np.array(image.convert("RGB")))
            elif isinstance(image, Tensor):
                rgb = image.permute(1, 2, 0) if image.ndim == 3 else image
            else:
                raise TypeError("Expected PIL or CHW tensor camera images")
            if rgb.dtype != torch.uint8 or rgb.shape != (self.image_size, self.image_size, 3):
                raise ValueError("Expected square A3 uint8 RGB at the configured image size")
            pixels.append(rgb)
        return {
            "pixel_values": torch.stack(pixels),
            "image_grid_thw": torch.tensor([[1, self.grid, self.grid]] * len(pixels), dtype=torch.long),
        }


class DinoVisionBridge(nn.Module):
    """Learn a spatial 2D patch merger and project into the Qwen embedding space."""

    def __init__(self, encoder: DinoEncoder, out_dim: int, merge_size: int = 2):
        super().__init__()
        if merge_size < 1 or encoder.grid % merge_size or out_dim < 1:
            raise ValueError("DINO grid and Qwen patch merger are incompatible")
        self.encoder = encoder
        self.spatial_merge_size = merge_size
        width = DINO_DIM * merge_size**2
        self.projector = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 768), nn.GELU(), nn.Linear(768, out_dim))

    @property
    def dtype(self) -> torch.dtype:
        return self.encoder.mean.dtype

    def project(self, patches: Tensor) -> Tensor:
        grid, m = self.encoder.grid, self.spatial_merge_size
        if patches.ndim != 4 or patches.shape[1:] != (grid, grid, DINO_DIM):
            raise ValueError("Expected unmerged DINO [images, H, W, features] patches")
        n, side = patches.shape[0], grid // m
        cells = patches.reshape(n, side, m, side, m, DINO_DIM).permute(0, 1, 3, 2, 4, 5)
        return self.projector(cells.reshape(n, side**2, -1).to(next(self.projector.parameters())))

    def forward(self, pixel_values: Tensor, *, grid_thw: Tensor, return_dict: bool = True):
        if not return_dict:
            raise ValueError("REKI uses return_dict=True for vision features")
        n = pixel_values.shape[0]
        grid = self.encoder.grid
        expected = grid_thw.new_tensor([1, grid, grid]).expand(n, 3)
        if grid_thw.dtype != torch.long or not torch.equal(grid_thw, expected):
            raise ValueError("Unexpected Qwen placeholder grid for the DINO RGB input")
        # REKI/HF cast RGB to the VLM dtype; all byte values are exact in bf16.
        patches = self.encoder.encode_images(pixel_values.to(torch.uint8))
        return BaseModelOutputWithPooling(pooler_output=self.project(patches).flatten(0, 1).to(self.dtype))


def install_dino_vision(reki, vision: DinoVisionBridge) -> None:
    """Replace a loaded native tower and freeze all weights except the new projector."""
    spec = reki.spec
    if tuple(spec.camera_keys) != CAMERAS or (
        spec.state_dim, spec.action_dim, spec.prompt_fps, spec.n_action_steps
    ) != (8, 8, 20, 20) or reki.train_cfg.image_size != IMAGE_SIZE:
        raise ValueError("Expected the native three-camera A3 256px / 20x8 checkpoint")
    if reki.policy._compiled:
        raise ValueError("DINO replacement requires eager REKI; disable compile")
    vwe = reki.policy.model.vlm_with_expert
    native = vwe.image_encoder
    if isinstance(native, DinoVisionBridge):
        raise ValueError("DINO visual tower is already installed")
    ref = vwe.text_backbone.embed_tokens.weight
    if (
        vision.encoder.image_size != IMAGE_SIZE
        or native.patch_size != PATCH_SIZE
        or native.spatial_merge_size != vision.spatial_merge_size
        or vision.projector[-1].out_features != ref.shape[1]
    ):
        raise ValueError("DINO replacement does not match native Qwen token geometry")
    processor = DinoImageProcessor(IMAGE_SIZE, vision.spatial_merge_size)
    reki.policy.requires_grad_(False)
    vision.encoder.to(device=ref.device, dtype=ref.dtype).requires_grad_(False).eval()
    vision.projector.to(device=ref.device, dtype=torch.float32).requires_grad_(True)
    vwe.mm_model.visual = vision
    reki.preprocessor._fast_img = processor
    if reki.preprocessor.token_cache is not None:
        reki.preprocessor.token_cache.clear()
    reki.reset()
