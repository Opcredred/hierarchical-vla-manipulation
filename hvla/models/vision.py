"""Pretrained ViT image encoder (DINOv2), partially fine-tuned.

The proposal's executor is "a vision transformer which will see the scene", fine-tuned rather
than trained from scratch. We use DINOv2 ViT-S/14 (22M params). The first `frozen_blocks`
transformer blocks are frozen and run without gradients; only the remaining blocks and the final
norm are trained. That keeps fine-tuning within 6 GB of VRAM. Output: CLS token + patch tokens
average-pooled to a pool×pool grid.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_VIT = "facebook/dinov2-small"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ViTEncoder(nn.Module):
    def __init__(self, name: str = DEFAULT_VIT, frozen_blocks: int = 8):
        super().__init__()
        from transformers import AutoModel
        self.vit = AutoModel.from_pretrained(name)
        self.dim = self.vit.config.hidden_size
        self.patch = self.vit.config.patch_size
        layers = self.vit.encoder.layer
        self.frozen_blocks = min(frozen_blocks, len(layers))
        for p in self.vit.embeddings.parameters():
            p.requires_grad_(False)
        for blk in layers[: self.frozen_blocks]:
            for p in blk.parameters():
                p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, img: torch.Tensor, size: int, pool: int):
        """img: float [B,3,H,W] in [0,1]. Resized to size×size (multiple of 14).
        Returns [B, 1 + pool*pool, D]: CLS then pooled patch grid."""
        x = F.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        layers = self.vit.encoder.layer
        with torch.no_grad():
            h = self.vit.embeddings(x)
            for blk in layers[: self.frozen_blocks]:
                h = _block(blk, h)
        for blk in layers[self.frozen_blocks:]:
            h = _block(blk, h)
        h = self.vit.layernorm(h)
        cls, patches = h[:, :1], h[:, 1:]
        g = size // self.patch
        patches = patches.transpose(1, 2).reshape(h.shape[0], self.dim, g, g)
        patches = F.adaptive_avg_pool2d(patches, pool).flatten(2).transpose(1, 2)
        return torch.cat([cls, patches], dim=1)


def _block(blk, h):
    out = blk(h)
    return out[0] if isinstance(out, (tuple, list)) else out  # transformers 4.x returns a tuple
