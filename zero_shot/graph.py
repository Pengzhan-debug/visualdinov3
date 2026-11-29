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
def build_edges(feat_map, k=8, window=5, temp=0.1, spatial=False):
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
    r = window // 2
    offs = _offset_table(r, device)  # [M,2]
    ys = torch.arange(h, device=device).repeat_interleave(w)  # [N]
    xs = torch.arange(w, device=device).repeat(h)            # [N]

    cand_y = ys[:, None] + offs[None, :, 0]  # [N,M]
    cand_x = xs[:, None] + offs[None, :, 1]
    valid = (cand_y >= 0) & (cand_y < h) & (cand_x >= 0) & (cand_x < w)
    cand_idx = (cand_y.clamp(0, h - 1) * w + cand_x.clamp(0, w - 1))  # [N,M]

    k = min(k, offs.shape[0])
    if spatial:
        distance = offs.square().sum(-1).expand(N, -1)
        nearest = distance.masked_fill(~valid, torch.iinfo(distance.dtype).max)
        topi = nearest.topk(k, largest=False, dim=-1).indices
        weights = valid.gather(1, topi).float()
        weights /= weights.sum(dim=-1, keepdim=True).clamp_min(1)
        return cand_idx.gather(1, topi), weights, (h, w)

    feats = F.normalize(feat_map.reshape(C, N).transpose(0, 1).float(), dim=-1)
    neigh = feats[cand_idx]
    sim = (feats[:, None, :] * neigh).sum(-1).masked_fill(~valid, -2.0)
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


def propagate_map(z_map, idx, a, grid_hw, alpha=0.3, gate=None, residual=False):
    """Down/up-sample a ``[H,W]`` map around a propagation on the grid ``grid_hw``."""
    H, W = z_map.shape
    h, w = grid_hw
    dev = z_map.device if idx is None else idx.device
    g = F.interpolate(z_map.float()[None, None].to(dev), size=(h, w), mode='bilinear',
                      align_corners=False)
    out = g if idx is None else propagate(g, idx, a, alpha=alpha, gate=gate).view_as(g)
    correction = out - g if residual else out
    output = F.interpolate(correction, size=(H, W), mode='bilinear',
                           align_corners=False)[0, 0].cpu()
    return z_map.float().cpu() + output if residual else output


FIXED_PROPAGATION_MODES = ('replace', 'resample', 'spatial', 'residual')


def fixed_map(z_map, feat_map, *, mode='replace', alpha=0.3, k=8, window=5):
    """Evaluate the fixed graph or a control on the same DINO patch grid."""
    if mode not in FIXED_PROPAGATION_MODES:
        raise ValueError(f'Unknown fixed propagation mode: {mode}')
    if mode == 'resample':
        return propagate_map(z_map.to(feat_map.device), None, None, feat_map.shape[-2:])
    idx, weights, grid = build_edges(feat_map, k=k, window=window, spatial=mode == 'spatial')
    return propagate_map(z_map, idx, weights, grid, alpha=alpha,
                         residual=mode in ('residual', 'spatial'))


__all__ = ['build_edges', 'propagate', 'propagate_map', 'fixed_map', 'FIXED_PROPAGATION_MODES']
