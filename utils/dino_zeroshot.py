"""Training-free intra-image structural anomaly scores from frozen DINOv3.

Pure zero-shot counterpart of ``utils/dino_memory.py``: no normal reference
images, no training, no labels. Every score is computed from the patch-relation
structure *of the test image itself*.

Rationale: DINOv3 is trained with Gram anchoring, which explicitly regularizes
pairwise patch-similarity structure. Normal patches of one object therefore
share a consistent relation profile; defective patches deviate from it even
when no external normal reference is available.

Scoring methods (per layer, per image, higher = more anomalous):
  rarity        1 - mean cosine similarity to all other patches
  self_knn      1 - mean of the top-3 cosine similarities to the image's own
                patches (excluding self) -- the intra-image PatchCore analog
  gram_profile  mean_j |S[i, j] - median_i' S[i', j]|
  gram_lowrank  mean_j |S - S_k| where S_k is the rank-k approximation of the
                patch Gram matrix (S = normalize(F) @ normalize(F).T)
  local_smooth  1 - mean cosine similarity to the 8 spatial neighbours
  feat_norm     raw feature L2 norm (DINOv3 high-norm outlier tokens)

Layer combination uses per-image robust z-scores (median / MAD), so no external
calibration set is required.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

METHODS = ("rarity", "self_knn", "gram_profile", "gram_lowrank", "local_smooth", "feat_norm")


def robust_z(x, clamp=None):
    """Per-image robust standardization: (x - median) / (1.4826 * MAD).

    ``clamp`` defaults to None: clamping heavy-tailed anomaly maps saturates the
    top pixels and destroys AP/F1 ranking.
    """
    med = x.median()
    mad = (x - med).abs().median().clamp_min(1e-6)
    z = (x - med) / (1.4826 * mad)
    return z if clamp is None else z.clamp(-clamp, clamp)


def _gram(feats):
    """L2-normalized patch Gram matrix. ``feats`` is ``[N, C]``."""
    f = F.normalize(feats.float(), dim=-1, eps=1e-8)
    return f @ f.t()


_GRAM_METHODS = ("rarity", "self_knn", "gram_profile", "gram_lowrank")


def _score_one(fmap, method, lowrank_k=16, sim=None):
    """Structural score for one image and one layer.

    Args:
        fmap: ``[C, h, w]`` DINOv3 feature map.
        sim: optional precomputed Gram matrix (``[N, N]``) to share across
            methods; computed on demand when ``None``.
    Returns:
        ``[h, w]`` score map.
    """
    c, h, w = fmap.shape
    feats = fmap.permute(1, 2, 0).reshape(h * w, c)  # [N, C]

    if method == "local_smooth":
        f = F.normalize(feats.float(), dim=-1, eps=1e-8).view(h, w, c)
        f = f.permute(2, 0, 1).unsqueeze(0)  # [1, C, h, w]
        pad = F.pad(f, (1, 1, 1, 1), mode="replicate")
        neigh = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neigh.append(pad[:, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
        neigh = torch.stack(neigh, dim=0)  # [8, 1, C, h, w]
        sim = (neigh * f.unsqueeze(0)).sum(dim=2).mean(dim=0)[0]  # [h, w]
        return 1.0 - sim

    if method == "feat_norm":
        return feats.float().norm(dim=1).view(h, w)

    if sim is None:
        sim = _gram(feats)  # [N, N]

    if method == "rarity":
        score = 1.0 - sim.mean(dim=1)
    elif method == "self_knn":
        n = sim.shape[0]
        sim = sim.clone()
        sim.fill_diagonal_(-1e4)  # exclude the patch itself
        k = min(3, n - 1)
        score = 1.0 - sim.topk(k, dim=1).values.mean(dim=1)
    elif method == "gram_profile":
        med = sim.median(dim=0).values  # [N] median relation profile
        score = (sim - med.unsqueeze(0)).abs().mean(dim=1)
    elif method == "gram_lowrank":
        u, s, vh = torch.linalg.svd(sim, full_matrices=False)
        k = min(lowrank_k, s.numel())
        approx = (u[:, :k] * s[:k]) @ vh[:k]
        score = (sim - approx).abs().mean(dim=1)
    else:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")

    return score.view(h, w)


def score_layers(feats, method, lowrank_k=16):
    """Apply scoring method(s) to every layer of an extractor output.

    The Gram matrix is computed once per image/layer and shared by all
    requested methods (it is the dominant cost).

    Args:
        feats: list over layers of ``[B, C, h, w]`` DINOv3 features.
        method: one method name, or a list of names.
    Returns:
        For a name: list over layers of ``[B, h, w]`` scores.
        For a list: dict ``name -> list over layers of [B, h, w]``.
    """
    single = isinstance(method, str)
    methods = [method] if single else list(method)
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"unknown method {m!r}; expected one of {METHODS}")

    out = {m: [] for m in methods}
    for fmap in feats:
        c = fmap.shape[1]
        h, w = fmap.shape[2], fmap.shape[3]
        per_img = {m: [] for m in methods}
        for i in range(fmap.shape[0]):
            shared = None
            if any(m in _GRAM_METHODS for m in methods):
                shared = _gram(fmap[i].permute(1, 2, 0).reshape(h * w, c))
            for m in methods:
                per_img[m].append(_score_one(fmap[i], m, lowrank_k, sim=shared))
        for m in methods:
            out[m].append(torch.stack(per_img[m], dim=0).float())
    return out[methods[0]] if single else out


class DINOv3IntraImageAnomaly(nn.Module):
    """Per-image structural anomaly maps from a frozen DINOv3 extractor.

    Args:
        extractor: an instantiated ``DINOv3PatchFeatures`` (shares the backbone).
        method: one of ``METHODS``.
        lowrank_k: rank used by ``gram_lowrank``.
    """

    def __init__(self, extractor, method="gram_profile", lowrank_k=16):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
        self.extractor = extractor
        self.method = method
        self.lowrank_k = int(lowrank_k)

    @torch.no_grad()
    def score(self, clip_normalized_x):
        """Return per-layer score maps ``[B, h, w]`` for a batch."""
        return score_layers(self.extractor(clip_normalized_x), self.method, self.lowrank_k)

    @torch.no_grad()
    def map(self, clip_normalized_x, size):
        """Return a combined, robust-standardized ``[B, size, size]`` map."""
        layer_maps = self.score(clip_normalized_x)
        combined = combine_intra_layers(layer_maps)  # [B, h, w]
        return F.interpolate(
            combined.unsqueeze(1), size=(size, size), mode="bilinear", align_corners=False
        ).squeeze(1)


def combine_intra_layers(layer_maps, clamp=None):
    """Per-image robust-z per layer, then average over layers.

    Args:
        layer_maps: list over layers of ``[B, h, w]`` raw structural scores.
        clamp: optional absolute cap on the standardized values.
    Returns:
        ``[B, h, w]`` combined map.
    """
    z = [robust_z(m, clamp=clamp) for m in layer_maps]
    return torch.stack(z, dim=0).mean(dim=0)
