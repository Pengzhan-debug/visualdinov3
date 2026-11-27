"""Stage-3 cross-boundary propagation gate.

A tiny MLP reads per-edge descriptors (multi-layer DINOv3 similarity, relative
distance, absolute score difference) and outputs ``g_ij in [0,1]``.  The fixed
graph ``a_ij`` comes from ``zero_shot.graph.build_edges``.  Propagation::

    Z_out(i) = Z_i + alpha * sum_j a_ij * g_ij * (Z_j - Z_i)

Edge labels come from the source masks at patch-grid resolution:
  * patch defect ratio >= 0.05 -> "defect", == ~0 -> "normal"
  * normal|defect edge -> 0 (do not share evidence across the boundary)
  * same-status edge     -> 1
  * ambiguous edge       -> skipped (label -1)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeGateMLP(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, features):
        return torch.sigmoid(self.net(features).squeeze(-1))  # [N,k]


@torch.no_grad()
def edge_features(dino_feats, dino_layers, idx, z_flat, grid_hw):
    """Per-edge descriptors ``[N,k,F]`` for the gate."""
    h, w = grid_hw
    N = h * w
    sims = []
    for j, _lid in enumerate(dino_layers):
        f = dino_feats[j][0]
        C = f.shape[0]
        fn = F.normalize(f.reshape(C, N).transpose(0, 1).float(), dim=-1)  # [N,C]
        sims.append((fn[:, None, :] * fn[idx]).sum(-1))                     # [N,k]
    ys = torch.arange(h, device=idx.device).repeat_interleave(w)
    xs = torch.arange(w, device=idx.device).repeat(h)
    dy = (ys[idx] - ys[:, None]).float() / h
    dx = (xs[idx] - xs[:, None]).float() / w
    dist = torch.sqrt(dy ** 2 + dx ** 2)
    zf = z_flat.reshape(-1)
    zdiff = (zf[:, None] - zf[idx]).abs()
    return torch.stack(sims + [dist, zdiff], dim=-1)


@torch.no_grad()
def edge_labels(mask_grid, idx, defect_thr=0.05, normal_thr=0.005):
    """``[N,k]`` labels in {0,1} with -1 marking ignored edges."""
    m = mask_grid.reshape(-1).float()
    mi = m[:, None]
    mj = m[idx]
    di, dj = mi >= defect_thr, mj >= defect_thr
    ni, nj = mi <= normal_thr, mj <= normal_thr
    label = torch.full_like(mi.expand_as(mj), -1.0)
    cross = (ni & dj) | (di & nj)
    same = (di & dj) | (ni & nj)
    label[cross] = 0.0
    label[same] = 1.0
    return label


def gate_bce(gate, label):
    """Class-balanced BCE: 1:1 effective weight on label-0 / label-1 edges.

    Source masks are dominated by same-normal edges (label 1); without balancing
    the gate collapses to all-ones and reduces to fixed propagation.
    """
    zero = (label == 0)
    one = (label == 1)
    if zero.sum() == 0 or one.sum() == 0:
        valid = label >= 0
        if valid.sum() == 0:
            return gate.sum() * 0.0
        return F.binary_cross_entropy(gate[valid].clamp(1e-6, 1 - 1e-6), label[valid])
    b0 = F.binary_cross_entropy(gate[zero].clamp(1e-6, 1 - 1e-6), torch.zeros_like(gate[zero]))
    b1 = F.binary_cross_entropy(gate[one].clamp(1e-6, 1 - 1e-6), torch.ones_like(gate[one]))
    return 0.5 * (b0 + b1)


def mask_to_grid(mask, grid_hw):
    """``[H,W]`` 0/1 mask -> ``[h,w]`` patch defect-area ratio."""
    h, w = grid_hw
    m = torch.as_tensor(mask).float()[None, None]
    return F.adaptive_avg_pool2d(m, (h, w))[0, 0]


__all__ = ['EdgeGateMLP', 'edge_features', 'edge_labels', 'gate_bce', 'mask_to_grid']
