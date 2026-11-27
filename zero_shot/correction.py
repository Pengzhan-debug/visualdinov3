"""Stage-2 DINOv3 local correction head.

Takes frozen CLIP SAF patch grids and frozen DINOv3 features at the same
(normalised image) locations, concatenates them and predicts a *signed*
correction ``delta`` so that::

    Z1 = Z0 + delta

The last convolution is zero-initialised, so training starts from Z1 == Z0.
Only the projection + head parameters are trainable; CLIP and DINOv3 are
frozen and run under ``no_grad`` in the caller.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalCorrectionHead(nn.Module):
    def __init__(self, clip_dim=1024, dino_dim=1024, proj_dim=128,
                 layers=(12, 18), hidden=256):
        super().__init__()
        self.layers = tuple(layers)
        self.proj = nn.ModuleDict({
            f'l{l}': nn.Conv2d(dino_dim, proj_dim, 1) for l in self.layers})
        self.head = nn.Sequential(
            nn.Conv2d(clip_dim + proj_dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, clip_grids, dino_feats, dino_layers, out_size):
        """Return ``delta`` [1,1,H,W].

        Args:
            clip_grids: {layer_id: [1,C,g,g]} (detached, any device)
            dino_feats: list of [1,1024,h,w] (detached)
            dino_layers: list of layer ids aligned with the feature list
        """
        deltas = []
        for l in self.layers:
            clip_g = clip_grids[l].to(next(self.parameters()).device).float()
            di = dino_layers.index(l)
            dino_f = dino_feats[di].float()
            dino_f = F.interpolate(dino_f, size=clip_g.shape[-2:], mode='bilinear',
                                   align_corners=False)
            dino_p = self.proj[f'l{l}'](dino_f)
            fused = torch.cat([clip_g, dino_p], dim=1)
            deltas.append(self.head(fused))
        delta = torch.stack(deltas, 0).mean(0)
        return F.interpolate(delta, size=(out_size, out_size), mode='bilinear',
                             align_corners=False)


def focal_dice_loss(z1, mask, weight=None, focal_gamma=2.0):
    """Weighted binary focal + dice on a raw score map.

    Args:
        z1: [1,1,H,W] logits.
        mask: [1,1,H,W] in {0,1}.
        weight: optional per-pixel weight map [1,1,H,W] (defaults to 1).
    """
    z1 = z1.reshape(-1)
    target = mask.reshape(-1).float()
    w = torch.ones_like(z1) if weight is None else weight.reshape(-1).float()

    p = torch.sigmoid(z1)
    ce = F.binary_cross_entropy_with_logits(z1, target, reduction='none')
    pt = p * target + (1 - p) * (1 - target)
    focal = (1 - pt).clamp_min(1e-6) ** focal_gamma * ce
    focal = (focal * w).sum() / w.sum().clamp_min(1e-6)

    p2 = torch.sigmoid(z1) * w
    t2 = target * w
    inter = (p2 * t2).sum()
    dice = 1 - (2 * inter + 1.0) / (p2.sum() + t2.sum() + 1.0)
    return focal + dice


__all__ = ['LocalCorrectionHead', 'focal_dice_loss']
