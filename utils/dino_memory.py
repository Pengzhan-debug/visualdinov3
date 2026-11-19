"""DINOv3 patch-memory anomaly scoring (training-free verification utility).

Purpose
-------
Provide a *structural* anomaly signal that is independent of the CLIP
token-similarity branch:

    normal train patches --(DINOv3)--> patch memory bank
    test patches --(DINOv3)--> cosine kNN distance -> anomaly map

Design choices kept deliberately simple for a first verification:
  * Frozen DINOv3 ViT-L/16, layers 6/12/18/24 (1-based).
  * L2-normalized patch features, cosine distance, kNN with k=3.
  * Random patch subsampling instead of greedy coreset (fast; revisit later).
  * No foreground masking yet (background is consistent in MVTec/VisA).
  * Per-layer standardization uses held-out *normal* images only.

The extractor fixes the preprocessing bug in ``utils/dino_teacher.py``:
the backbone receives CLIP-normalized tensors there, but DINOv3 expects
ImageNet mean/std. Here we de-normalize CLIP and re-normalize for DINO.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from VisualAD_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD

DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD = (0.229, 0.224, 0.225)


class DINOv3PatchFeatures(nn.Module):
    """Frozen DINOv3 ViT-L/16 feature extractor with correct normalization.

    Input is expected to be CLIP-normalized (as produced by ``utils.transforms``).
    Output is a list of ``[B, 1024, h, w]`` feature maps, one per requested layer.
    """

    def __init__(self, layers=(6, 12, 18, 24), device="cuda:0"):
        super().__init__()
        import timm

        self.layers = tuple(layers)
        self.device_name = device
        out_indices = tuple(l - 1 for l in self.layers)  # 1-based -> 0-based
        self.backbone = timm.create_model(
            "vit_large_patch16_dinov3",
            pretrained=True,
            features_only=True,
            out_indices=out_indices,
        ).to(device).eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.register_buffer("clip_mean", torch.tensor(OPENAI_DATASET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor(OPENAI_DATASET_STD).view(1, 3, 1, 1))
        self.register_buffer("dino_mean", torch.tensor(DINO_MEAN).view(1, 3, 1, 1))
        self.register_buffer("dino_std", torch.tensor(DINO_STD).view(1, 3, 1, 1))
        self.to(device)

    def _prepare(self, x):
        x = x.to(self.device_name)
        x = x.float()
        # CLIP-normalized -> raw RGB -> DINO-normalized
        x = x * self.clip_std + self.clip_mean
        x = (x - self.dino_mean) / self.dino_std
        # ViT-L/16 needs spatial dims divisible by 16; 518 -> 512
        _, _, h, w = x.shape
        h16, w16 = (h // 16) * 16, (w // 16) * 16
        if (h, w) != (h16, w16):
            x = F.interpolate(x, size=(h16, w16), mode="bicubic", align_corners=False)
        return x

    @torch.no_grad()
    def forward(self, clip_normalized_x):
        feats = self.backbone(self._prepare(clip_normalized_x))
        return [f.float() for f in feats]


class ClassPatchMemory:
    """Per-class patch memory for one or more feature layers."""

    def __init__(self, max_patches_per_layer=10000, knn_k=3, seed=0):
        self.max_patches = int(max_patches_per_layer)
        self.knn_k = int(knn_k)
        self.seed = int(seed)
        self.memory = []  # list of [M_l, C] float16 CPU, one per layer

    def build(self, feature_maps_list):
        """Build memory from normal images.

        Args:
            feature_maps_list: list over layers of ``[B, C, h, w]`` tensors.
        """
        self.memory = []
        for fmap in feature_maps_list:
            b, c, h, w = fmap.shape
            patches = fmap.permute(0, 2, 3, 1).reshape(-1, c).float()
            patches = F.normalize(patches, dim=-1, eps=1e-8)
            n = patches.shape[0]
            if n > self.max_patches:
                g = torch.Generator().manual_seed(self.seed)
                idx = torch.randperm(n, generator=g)[: self.max_patches]
                patches = patches[idx]
            self.memory.append(patches.half().cpu())
        return self

    def to(self, device):
        self.memory = [m.to(device) for m in self.memory]
        return self

    def score_layer(self, q, mem, chunk=256):
        """Cosine kNN distance for one layer.

        Args:
            q: ``[B, C, h, w]`` query feature map.
            mem: ``[M, C]`` L2-normalized memory (any device/dtype).
        Returns:
            ``[B, h, w]`` distance map (higher = more anomalous).
        """
        b, c, h, w = q.shape
        q = q.permute(0, 2, 3, 1).reshape(-1, c).float()
        q = F.normalize(q, dim=-1, eps=1e-8)
        mem = mem.to(q.device).float()
        k = min(self.knn_k, mem.shape[0])
        out = []
        for start in range(0, q.shape[0], chunk):
            sim = q[start:start + chunk] @ mem.t()  # [n, M]
            vals = sim.topk(k, dim=1).values
            out.append(1.0 - vals.mean(dim=1))
        dist = torch.cat(out, dim=0)
        return dist.view(b, h, w)

    @torch.no_grad()
    def score(self, feature_maps_list):
        """Score a batch against the memory.

        Returns:
            list over layers of ``[B, h, w]`` distance maps.
        """
        return [
            self.score_layer(fmap, mem)
            for fmap, mem in zip(feature_maps_list, self.memory)
        ]


def combine_layer_maps(layer_maps, layer_stats):
    """Standardize each layer with normal-calibration stats and average."""
    z = []
    for m, (mean, std) in zip(layer_maps, layer_stats):
        z.append((m - mean) / max(float(std), 1e-6))
    return torch.stack(z, dim=0).mean(dim=0)  # [B, h, w]


def map_stats(layer_maps):
    """Per-layer (mean, std) over all pixels of normal calibration maps."""
    stats = []
    for m in layer_maps:
        stats.append((float(m.mean().item()), float(m.std().item())))
    return stats


def resize_maps(maps, size, mode="bilinear"):
    """Resize ``[B, h, w]`` maps to ``[B, size, size]``."""
    return F.interpolate(
        maps.unsqueeze(1), size=(size, size), mode=mode, align_corners=False
    ).squeeze(1)
