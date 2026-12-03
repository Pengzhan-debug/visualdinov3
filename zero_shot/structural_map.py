"""Dense structural evidence learned from source masks and local edits."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from zero_shot.evidence import pool_relation_regions


STRUCTURE_OPERATIONS = ('flip', 'displace', 'replace')
EDIT_MIN_CHANGE = 0.08


def structure_edit(image, feature, operation, rng, grid=4):
    """Return a feathered edit and a mask of materially changed pixels."""
    height, width = image.shape[-2] // grid, image.shape[-1] // grid
    anchor = rng.choice([y * grid + x for y in range(1, grid - 1) for x in range(1, grid - 1)])

    def tile(index):
        y, x = divmod(index, grid)
        return (..., slice(y * height, (y + 1) * height), slice(x * width, (x + 1) * width))

    def fade(length):
        axis = torch.arange(length, device=image.device)
        return (torch.minimum(axis, axis.flip(0)) / max(length // 10, 1)).clamp(max=1)

    weight = (fade(height)[:, None] * fade(width)[None, :]).to(image.dtype)
    changed = image.clone()
    roi = tile(anchor)
    if operation == 'flip':
        changed[roi] = torch.lerp(image[roi], image[roi].flip((rng.choice((-2, -1)),)), weight)
    elif operation == 'displace':
        neighbor = tile(anchor + rng.choice((-grid, -1, 1, grid)))
        changed[roi] = torch.lerp(image[roi], image[neighbor], weight)
        changed[neighbor] = torch.lerp(image[neighbor], image[roi], weight)
    elif operation == 'replace':
        regions = F.normalize(pool_relation_regions(feature, (grid,))[0].float(), dim=-1)
        similarity = regions @ regions[anchor]
        similarity[anchor] = -torch.inf
        donor = tile(rng.choice(similarity.topk(3).indices.tolist()))
        changed[roi] = torch.lerp(image[roi], image[donor], weight)
    else:
        raise ValueError(f'Unknown structure perturbation: {operation}')
    mask = (changed - image).abs().amax(dim=-3, keepdim=True) > EDIT_MIN_CHANGE
    return changed, mask


class StructuralMapHead(nn.Module):
    def __init__(self, layers, channels=1024, hidden=64):
        super().__init__()
        self.layers = tuple(layers)
        self.projections = nn.ModuleList(nn.Conv2d(channels, hidden, 1) for _ in layers)
        self.predictor = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, dilation=2, padding=2), nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, features, layer_ids):
        projected = []
        for layer, projection in zip(self.layers, self.projections):
            feature = features[layer_ids.index(layer)].permute(0, 2, 3, 1)
            projected.append(projection(F.layer_norm(feature, (feature.shape[-1],)).permute(0, 3, 1, 2)))
        local = torch.stack(projected).mean(0)
        context = local - local.mean(dim=(-2, -1), keepdim=True)
        return self.predictor(torch.cat((local, context), dim=1))


def load_structural_map(path, profile, device, *, audit_classes=()):
    artifact = torch.load(path, map_location='cpu')
    if artifact['profile'] != profile:
        raise ValueError('Structural map checkpoint was trained with a different evidence profile')
    if audit_classes and not set(audit_classes).issubset(artifact['training']['holdout_classes']):
        raise ValueError('Structural edit audits require classes held out of this head')
    if (not 0 < artifact['patch_ratio'] <= 1
            or any(not math.isfinite(s['mean']) or not math.isfinite(s['std']) or s['std'] <= 0
                   for s in (artifact['calibration']['image'], artifact['calibration']['pixel']))):
        raise ValueError('Invalid structural map calibration')
    model = StructuralMapHead(**artifact['model']).to(device)
    model.load_state_dict(artifact['state_dict'])
    return model.eval(), artifact['calibration'], artifact['patch_ratio']
