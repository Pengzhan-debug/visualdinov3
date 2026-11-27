"""Sparse local graph over DINOv3 patches + score propagation.

Graph structure (shared by the fixed and gated variants):
  for each patch pick the top-k most similar patches inside a (2r+1)^2 window
  (excluding self), weight them with a temperature softmax of cosine similarity.

Propagation follows the plan::

    Z_out(i) = Z_i + alpha * sum_j a_ij * g_ij * (Z_j - Z_i)

``g_ij = 1`` gives fixed propagation (A1).  A learned gate in ``[0,1]`` yields
the cross-boundary variant (A2/B2).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _offset_table(r, device):
    offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if not (dy == 0 and dx == 0)]
    return torch.tensor(offs, dtype=torch.long, device=device)  # [M,2]


@torch.no_grad()
def build_edges(feat_map, k=8, window=5, temp=0.1):
    """Build top-k local affinity edges.

    Args:
        feat_map: ``[1,C,h,w]`` or ``[C,h,w]`` DINOv3 features.
    Returns:
        idx ``[N,k]`` neighbour node ids, a ``[N,k]`` softmax weights, (h,w).
    """
    if feat_map.dim() == 4:
        feat_map = feat_map[0]
    C, h, w = feat_map.shape
    N = h * w
    device = feat_map.device
    feats = F.normalize(feat_map.reshape(C, N).transpose(0, 1).float(), dim=-1)  # [N,C]

    r = window // 2
    offs = _offset_table(r, device)  # [M,2]
    ys = torch.arange(h, device=device).repeat_interleave(w)  # [N]
    xs = torch.arange(w, device=device).repeat(h)            # [N]

    cand_y = ys[:, None] + offs[None, :, 0]  # [N,M]
    cand_x = xs[:, None] + offs[None, :, 1]
    valid = (cand_y >= 0) & (cand_y < h) & (cand_x >= 0) & (cand_x < w)
    cand_idx = (cand_y.clamp(0, h - 1) * w + cand_x.clamp(0, w - 1))  # [N,M]

    neigh = feats[cand_idx]  # [N,M,C]
    sim = (feats[:, None, :] * neigh).sum(-1)  # [N,M]
    sim = sim.masked_fill(~valid, -2.0)

    k = min(k, sim.shape[1])
    topv, topi = torch.topk(sim, k, dim=-1)  # [N,k]
    idx = cand_idx.gather(1, topi)            # [N,k]
    a = F.softmax(topv / temp, dim=-1)        # [N,k]
    return idx, a, (h, w)


def propagate(z, idx, a, alpha=0.3, gate=None):
    """One residual propagation step on a flattened score map ``z`` [N]."""
    z = z.reshape(-1).float()
    zn = z[idx]                       # [N,k]
    delta = zn - z[:, None]           # [N,k]
    w = a if gate is None else a * gate
    return z + alpha * (w * delta).sum(-1)


def propagate_map(z_map, idx, a, grid_hw, alpha=0.3, gate=None):
    """Down/up-sample a ``[H,W]`` map around a propagation on the grid ``grid_hw``."""
    H, W = z_map.shape
    h, w = grid_hw
    dev = idx.device
    g = F.interpolate(z_map.float()[None, None].to(dev), size=(h, w), mode='bilinear',
                      align_corners=False)[0, 0].reshape(-1)
    out = propagate(g, idx, a, alpha=alpha, gate=gate).view(1, 1, h, w)
    return F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)[0, 0].cpu()


__all__ = ['build_edges', 'propagate', 'propagate_map']
