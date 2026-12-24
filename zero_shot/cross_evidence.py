"""Local CLIP-to-DINO cross-attention for the V2-F shared head."""
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from utils.scoring import reduce_anomaly_map
from zero_shot.shared_evidence import SharedEvidenceHead, normalize_feature


@torch.no_grad()
def cross_inputs(model, image):
    """Use one frozen CLIP pass for both the baseline and the two SAF grids."""
    feats, local, regions = model._dino_inputs(image)
    scorer = model.scorer
    encoded = scorer.encode_layers(image)
    grids, maps = {}, []
    for layer, amap, patch in scorer.layer_predictions(encoded, model.arms['frozen']):
        maps.append(amap[0].cpu())
        if layer in model.config['patch_layers']:
            batch, count, dim = patch.shape
            side = isqrt(count)
            if side * side != count:
                raise ValueError('Expected square CLIP patch grid without special tokens')
            grids[layer] = patch.transpose(1, 2).reshape(batch, dim, side, side).float()
    z0 = scorer.z0(maps, mode='sum')
    score = float(reduce_anomaly_map(z0, mode='topk_mean', topk_ratio=0.01))
    features = [*local, *(grids[k] for k in model.config['patch_layers'])]
    return (feats, features, regions), ('frozen', z0, score)


class LocalCrossAttention(nn.Module):
    def __init__(self, clip_dim, channels):
        super().__init__()
        self.query = nn.Conv2d(channels, 32, 1, bias=False)
        self.kv = nn.Conv2d(clip_dim, 64, 1, bias=False)
        self.out = nn.Conv2d(32, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, dino, clip):
        b, _, h, w = dino.shape
        clip = F.interpolate(clip.to(dino), (h, w), mode='bilinear', align_corners=False)
        q = self.query(normalize_feature(dino)).reshape(b, 4, 8, 1, h*w)
        kv = self.kv(normalize_feature(clip))
        # Unfold on the projected channels only. Padded neighbors receive no mass.
        k, v = F.unfold(kv, 5, padding=2).reshape(b, 2, 4, 8, 25, h*w).unbind(1)
        valid = F.unfold(dino.new_ones(1, 1, h, w), 5, padding=2).bool()
        logits = (q * k).sum(2) * (8 ** -0.5)
        weights = logits.masked_fill(~valid, -torch.inf).softmax(2)
        context = (weights.unsqueeze(2) * v).sum(3).reshape(b, 32, h, w)
        return dino + self.gamma * self.out(context)


class CrossEvidenceHead(SharedEvidenceHead):
    def __init__(self, local, structure, clip_dim):
        super().__init__(local, structure)
        with torch.random.fork_rng(devices=[]):
            self.cross = nn.ModuleList(LocalCrossAttention(clip_dim, p.out_channels)
                                       for p in self.projections)

    def project(self, features):
        if len(features) != 4:
            raise ValueError('Expected DINO 12/18 followed by CLIP 12/18')
        dino = super().project(features[:2])
        return [block(x, c) for block, x, c in zip(self.cross, dino, features[2:])]
