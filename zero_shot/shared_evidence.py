"""A shared DINO projection for local evidence and structural localization."""

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from zero_shot.evidence import patch_score, resize_logits, standardize
from zero_shot.graph import build_edges, propagate_map
from zero_shot.saf_full_model import FullModelArms, add_pixel_evidence, fused_image_score


CANDIDATE = 'shared_head'


def normalize_feature(feature):
    channels = feature.permute(0, 2, 3, 1)
    return F.layer_norm(channels, (channels.shape[-1],)).permute(0, 3, 1, 2)


def propagate_base_map(z0, last_feature):
    edges = build_edges(last_feature, k=8, window=5)
    return propagate_map(z0, *edges, alpha=0.3)


class SharedEvidenceHead(nn.Module):
    def __init__(self, old_local, old_structure):
        super().__init__()
        if len(old_local) != len(old_structure.projections):
            raise ValueError('Local and structural heads must use the same layers')
        self.projections = nn.ModuleList()
        self.local_readouts = nn.ModuleList()
        local_width = old_local[0][0].out_channels
        structure_width = old_structure.projections[0].out_channels
        width = local_width + structure_width
        self.structure_start = local_width
        with torch.no_grad():
            for (local_stem, _, local_readout), structure_stem in zip(old_local, old_structure.projections):
                stem = nn.Conv2d(local_stem.in_channels, width, 1).to(local_stem.weight)
                stem.weight.copy_(torch.cat((local_stem.weight, structure_stem.weight)))
                stem.bias.copy_(torch.cat((local_stem.bias, structure_stem.bias)))
                readout = nn.Conv2d(width, 1, 1).to(local_readout.weight)
                readout.weight.zero_()
                readout.weight[:, :local_width].copy_(local_readout.weight)
                readout.bias.copy_(local_readout.bias)
                self.projections.append(stem)
                self.local_readouts.append(readout)
            self.structure_readout = nn.Conv2d(width, structure_width, 1).to(old_structure.projections[0].weight)
            self.structure_readout.weight.zero_()
            self.structure_readout.bias.zero_()
        self.structure_predictor = deepcopy(old_structure.predictor)

    def project(self, features):
        return [projection(normalize_feature(feature)) for feature, projection in zip(features, self.projections)]

    def local_logits(self, projected):
        return torch.stack([readout(F.gelu(feature)) for readout, feature in
                            zip(self.local_readouts, projected)]).mean(0)

    def structure_logits(self, shared):
        # Start with the original structure channels as a direct copy.
        structure = shared[:, self.structure_start:] + self.structure_readout(shared)
        context = structure - structure.mean(dim=(-2, -1), keepdim=True)
        return self.structure_predictor(torch.cat((structure, context), dim=1))

    def forward(self, features):
        projected = self.project(features)
        return self.local_logits(projected), self.structure_logits(torch.stack(projected).mean(0))


class TaskAdapterHead(SharedEvidenceHead):
    """Residual detail and context paths after the shared 12/18 projections."""

    def __init__(self, old_local, old_structure, bottleneck):
        super().__init__(old_local, old_structure)
        width = self.projections[0].out_channels

        def adapter(dilation):
            block = nn.Sequential(
                nn.Conv2d(width, bottleneck, 1), nn.GELU(),
                nn.Conv2d(bottleneck, bottleneck, 3, padding=dilation, dilation=dilation,
                          groups=bottleneck, padding_mode='replicate'), nn.GELU(),
                nn.Conv2d(bottleneck, width, 1, bias=False))
            nn.init.zeros_(block[-1].weight)
            return block

        self.local_adapter = adapter(1)
        self.structure_adapter = adapter(2)

    def forward(self, features, *, split_image=False):
        projected = self.project(features)
        local = [x + self.local_adapter(x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
                 for x in projected]
        shared = torch.stack(projected).mean(0)
        maps = self.local_logits(local), self.structure_logits(shared + self.structure_adapter(shared))
        return (*maps, self.local_logits(projected)) if split_image else maps


class FixedEvidence(NamedTuple):
    features: list
    donor: torch.Tensor
    original: tuple
    topk: float
    relation: float
    propagated: torch.Tensor


class SharedEvidenceModel(FullModelArms):
    def __init__(self, checkpoint, evidence, structure, checkpoint_sha, holdout, device):
        super().__init__(checkpoint, {}, evidence, structure, checkpoint_sha, holdout, device)
        if tuple(self.config['patch_layers']) != (12, 18):
            raise ValueError('Expected the local evidence checkpoint from DINO layers 12 and 18')
        self.head = SharedEvidenceHead(self.evidence.local_heads, self.structure)

    @torch.no_grad()
    def fixed_evidence(self, image):
        feats, local, regions = self._dino_inputs(image)
        original = (self.evidence.patch_map(local), self.structure(feats, self.scorer.features_list))
        return self._fixed_terms(image, feats, local, regions, original)

    def _fixed_terms(self, image, feats, local, regions, original):
        relation = standardize(float(self.evidence.relation_score(regions)[0]), self.calibration['relation'])
        _, z0, topk = next(self._z0(image, self.arms))
        return FixedEvidence(local, feats[-1], original, topk, relation, propagate_base_map(z0, feats[-1]))

    def image_score(self, local_topk, fixed, z0_stats):
        patch = standardize(local_topk, self.calibration['patch'])
        return fused_image_score(fixed.topk, z0_stats, patch, fixed.relation)

    def pixel_map(self, logits, fixed):
        return self.pixel_map_from_propagated(logits, fixed.propagated)

    def pixel_map_from_propagated(self, logits, propagated):
        local, structure = [resize_logits(z, propagated.shape)[0, 0].cpu() for z in logits]
        local = standardize(local, self.calibration['pixel'])
        structure = standardize(structure, self.structure_stats['pixel']).clamp_min(0)
        return add_pixel_evidence(propagated, local, structure)

    def _paired_predictions(self, image, z0_stats):
        fixed = self.fixed_evidence(image)
        for name, logits in (('frozen', fixed.original), (CANDIDATE, self.head(fixed.features))):
            topk = float(patch_score(logits[0], self.config['patch_ratio'])[0])
            yield name, self.image_score(topk, fixed, z0_stats), self.pixel_map(logits, fixed).numpy()

    def evaluate(self, root, groups, out, stats):
        return self._evaluate_predictions(root, groups, out, ('frozen', CANDIDATE),
                                          lambda image: self._paired_predictions(image, stats['frozen']))
