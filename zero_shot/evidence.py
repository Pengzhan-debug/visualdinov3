"""Source-trained patch and spatial relation scores for a single image."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from utils.scoring import reduce_anomaly_map
from zero_shot.graph import build_edges
from zero_shot.image_scoring import scoring_profile


class PatchRelationHead(nn.Module):
    def __init__(self, patch_dim, layer_count, hidden=64, relation_grids=(4,)):
        super().__init__()
        self.relation_grids = tuple(relation_grids)
        self.local_heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(patch_dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))
            for _ in range(layer_count)
        )
        self.region_projection = nn.Linear(1024, hidden)
        self.query = nn.Parameter(torch.zeros(1, 1, hidden))
        self.positions = nn.Parameter(torch.zeros(1, 1 + sum(g * g for g in self.relation_grids), hidden))
        nn.init.normal_(self.positions, std=0.02)
        self.relations = nn.TransformerEncoderLayer(
            hidden, nhead=4, dim_feedforward=2 * hidden, dropout=0.0,
            activation='gelu', batch_first=True,
        )
        self.image_logit = nn.Linear(hidden, 1)

    def patch_map(self, features):
        maps = [head(F.layer_norm(f.permute(0, 2, 3, 1), (f.shape[1],)).permute(0, 3, 1, 2))
                for head, f in zip(self.local_heads, features)]
        return torch.stack(maps).mean(0)

    def relation_score(self, regions, *, token_residual=None):
        tokens = self.region_projection(F.layer_norm(regions, (regions.shape[-1],)))
        if token_residual is not None:
            tokens = tokens + token_residual
        tokens = torch.cat((self.query.expand(tokens.shape[0], -1, -1), tokens), dim=1)
        return self.image_logit(self.relations(tokens + self.positions)[:, 0]).squeeze(-1)


def pool_relation_regions(feature, grids=(4,)):
    return torch.cat([F.adaptive_avg_pool2d(feature, (g, g)).flatten(2).transpose(1, 2) for g in grids], dim=1)


def prepare_features(clip_out, dino_features, layer_ids, patch_layers, patch_input, relation_grids=(4,)):
    """Align both local controls to the same DINO grid and retain spatial order."""
    last = dino_features[-1]
    regions = pool_relation_regions(last, relation_grids)
    if patch_input == 'dino':
        return [dino_features[layer_ids.index(layer)] for layer in patch_layers], regions
    local = [
        F.interpolate(clip_out['grids'][layer].to(last.device), size=last.shape[-2:],
                      mode='bilinear', align_corners=False)
        for layer in patch_layers
    ]
    return local, regions


def perturb_regions(regions, rng):
    """Swap or duplicate two regions from the same image in feature space."""
    first, second = rng.sample(range(regions.shape[1]), 2)
    changed = regions.clone()
    changed[:, first] = regions[:, second]
    if rng.random() < 0.5:
        changed[:, second] = regions[:, first]
    return changed


def patch_score(logits, ratio):
    return reduce_anomaly_map(logits[:, 0], topk_ratio=ratio)


def resize_logits(logits, shape):
    return F.interpolate(logits, size=shape, mode='bilinear', align_corners=False)


def evidence_profile(args, scorer):
    profile = scoring_profile(args, scorer)
    keys = ('clip_checkpoint_sha256', 'restored_ln_post', 'image_size', 'z0_mode', 'topk_ratio')
    return {**{key: profile[key] for key in keys}, 'layers': list(scorer.features_list)}


def standardize(value, statistics):
    return (value - statistics['mean']) / statistics['std']


def gate_positive_residual(residual, patch_residual, feature, strength):
    """Attenuate positive residuals that lack support from similar nearby patches."""
    idx, affinity, grid = build_edges(feature, k=4, window=3)
    positive = patch_residual.reshape(-1).clamp_min(0)
    support = (affinity * positive[idx]).sum(-1) / positive.clamp_min(1e-6)
    gate = 1 - strength * (1 - support.clamp(0, 1))
    gate = resize_logits(gate.reshape(1, 1, *grid), residual.shape)[0, 0].to(residual.device)
    return residual.clamp_max(0) + gate * residual.clamp_min(0)
