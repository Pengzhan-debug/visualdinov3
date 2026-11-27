"""DINOv3 feature wrapper for the bank-free pipeline.

Reuses ``utils.dino_memory.DINOv3PatchFeatures`` which performs the correct
CLIP-normalized -> raw RGB -> ImageNet-normalized renormalization and the
518 -> 512 resize (the legacy ``utils.dino_teacher`` skips renormalization).
"""

from __future__ import annotations

import torch

from utils.dino_memory import DINOv3PatchFeatures


class DINOExtractor:
    def __init__(self, layers=(6, 12, 18, 24), device='cuda:0'):
        self.device = device
        self.layers = tuple(layers)
        self.features = DINOv3PatchFeatures(layers=self.layers, device=device).eval()

    @torch.no_grad()
    def extract(self, image):
        """CLIP-normalized image tensor -> list of ``[1,1024,h,w]`` float maps."""
        feats = self.features(image.to(self.device))
        return [f.float() for f in feats]

    @staticmethod
    def layer_patches(feat_map):
        """``[1,C,h,w]`` -> ``[h*w, C]`` (float, for cosine affinity)."""
        f = feat_map[0]
        C, h, w = f.shape
        return f.reshape(C, h * w).transpose(0, 1).contiguous(), (h, w)


__all__ = ['DINOExtractor']
