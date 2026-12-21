"""Training-only supervision of shared DINO features with frozen SCA anchors."""
import torch
from torch import nn
from torch.nn import functional as F


def balanced_margin(delta, masks, margin):
    # Fractional occupancy preserves small defects. Normalize each side separately.
    pos = F.interpolate(masks.to(delta), size=delta.shape[-2:], mode='area')
    neg = 1 - pos
    masses = torch.stack((pos.sum(), neg.sum()))
    costs = torch.stack(((pos * F.relu(margin - delta)).sum(),
                         (neg * F.relu(margin + delta)).sum()))
    return (costs / masses.clamp_min(1e-8)).sum() / (masses > 0).sum().clamp_min(1)


class AnchorGuidance(nn.Module):
    def __init__(self, scorer, head, layers, mode, margin):
        super().__init__()
        if mode not in ('matched', 'prototype', 'shuffled') or scorer.cross_attn is None:
            raise ValueError('V5 requires a known guidance mode and frozen SCA')
        self.indices = [list(scorer.features_list).index(k) for k in layers]
        self.mode, self.margin = mode, margin
        self.readers = nn.ModuleList([
            nn.Embedding(2, stem.out_channels) if mode == 'prototype' else
            nn.Linear(scorer.feature_dim, stem.out_channels, bias=False)
            for stem in head.projections])

    def anchors(self, encoded):
        _, abnormal, normal = encoded
        return torch.stack([torch.stack((abnormal[i], normal[i]), dim=1)
                            for i in self.indices], dim=1).detach()

    def forward(self, projected, anchors, masks, rng):
        if self.mode == 'shuffled':
            # Random derangement, independent of the pair/edit/view generators.
            order = list(range(len(anchors)))
            if len(order) < 2:
                raise ValueError('Anchor shuffling requires multiple images')
            while any(i == j for i, j in enumerate(order)):
                rng.shuffle(order)
            anchors = anchors[order]
        losses = []
        for i, (feature, reader) in enumerate(zip(projected, self.readers)):
            pair = (reader.weight[None] if self.mode == 'prototype'
                    else reader(anchors[:, i].detach().to(feature)))
            anomaly, normal = F.normalize(pair, dim=-1).unbind(1)
            direction = (anomaly - normal)[:, :, None, None]
            delta = (F.normalize(feature, dim=1) * direction).sum(1, keepdim=True)
            losses.append(balanced_margin(delta, masks, self.margin))
        return torch.stack(losses).mean()
