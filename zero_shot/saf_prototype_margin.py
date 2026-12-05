"""Rank real missed-defect patches above confusing normal patches during SAF fitting."""

from __future__ import annotations

from math import isqrt

import torch
import torch.nn.functional as F


def prototype_margin_loss(predicted, frozen, masks, *, margin, hard_patches, minimum_patch_coverage):
    """Use frozen scores to mine hard patches from interleaved normal/anomaly pairs."""
    if predicted.shape != frozen.shape or predicted.shape[0] != masks.shape[0] or predicted.shape[0] % 2:
        raise ValueError('Expected one score grid per image in complete normal/anomaly pairs')
    side = isqrt(predicted.shape[-1])
    if side < 1 or side * side != predicted.shape[-1]:
        raise ValueError('Expected a square native SAF patch grid')
    k = min(hard_patches, predicted.shape[-1])
    occupancy = F.adaptive_avg_pool2d(masks[1::2].unsqueeze(1).float(), (side, side)).flatten(1)

    # Preserve tiny defects by keeping the most occupied cells when all fall below the cutoff.
    positive = occupancy >= minimum_patch_coverage
    largest = occupancy.amax(dim=1, keepdim=True)
    positive = torch.where(positive.any(dim=1, keepdim=True), positive,
                           (occupancy == largest) & (largest > 0))
    normal_context = occupancy == 0
    teacher = frozen.detach().float()
    anomaly_teacher = teacher[1::2]
    pos_idx = anomaly_teacher.masked_fill(~positive, torch.inf).topk(k, dim=1, largest=False).indices
    ctx_idx = anomaly_teacher.masked_fill(~normal_context, -torch.inf).topk(k, dim=1).indices
    ref_idx = teacher[0::2].topk(k, dim=1).indices
    pos_valid = positive.gather(1, pos_idx)
    ctx_valid = normal_context.gather(1, ctx_idx)
    ref_valid = torch.ones_like(ref_idx, dtype=torch.bool)

    anomaly = predicted[1::2].float()
    pos = anomaly.gather(1, pos_idx)
    neg = torch.cat((anomaly.gather(1, ctx_idx), predicted[0::2].float().gather(1, ref_idx)), dim=1)
    valid = pos_valid.unsqueeze(-1) & torch.cat((ctx_valid, ref_valid), dim=1).unsqueeze(1)
    penalty = F.relu(margin + neg.unsqueeze(1) - pos.unsqueeze(-1))
    count = valid.sum(dim=(1, 2))
    per_pair = (penalty * valid).sum(dim=(1, 2)) / count.clamp_min(1)
    return per_pair.sum() / (count > 0).sum().clamp_min(1)
