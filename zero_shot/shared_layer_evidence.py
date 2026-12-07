"""Independent DINO layer additions for the two outputs of frozen F."""

from typing import NamedTuple

import torch
from torch import nn

from zero_shot.evidence import patch_score
from zero_shot.shared_evidence import SharedEvidenceModel, normalize_feature


LOCAL_6 = 'local_layer_6'
STRUCTURE_24 = 'structure_layer_24'


class LayerFeatures(NamedTuple):
    projected: list
    shared: torch.Tensor
    early: torch.Tensor
    late: torch.Tensor


class SharedLayerEvidenceModel(SharedEvidenceModel):
    def __init__(self, checkpoint, evidence, structure, checkpoint_sha, holdout, device, f_checkpoint):
        super().__init__(checkpoint, evidence, structure, checkpoint_sha, holdout, device)
        self.head.load_state_dict(torch.load(f_checkpoint, map_location='cpu'))
        self.head.requires_grad_(False).eval()
        self.early_index = self.scorer.features_list.index(6)
        self.late_index = self.scorer.features_list.index(24)
        first = self.head.projections[0]
        self.additions = nn.ModuleDict({
            name: nn.Conv2d(first.in_channels, first.out_channels, 1, bias=False).to(first.weight)
            for name in (LOCAL_6, STRUCTURE_24)
        })
        for adapter in self.additions.values():
            nn.init.zeros_(adapter.weight)

    def _layer_features(self, feats, local):
        projected = self.head.project(local)
        return LayerFeatures(projected, torch.stack(projected).mean(0),
                             normalize_feature(feats[self.early_index]), normalize_feature(feats[self.late_index]))

    @torch.no_grad()
    def layer_features(self, image):
        feats, local, _ = self._dino_inputs(image)
        return self._layer_features(feats, local)

    @torch.no_grad()
    def fixed_layers(self, image):
        feats, local, regions = self._dino_inputs(image)
        views = self._layer_features(feats, local)
        original = (self.head.local_logits(views.projected), self.head.structure_logits(views.shared))
        return self._fixed_terms(image, feats, local, regions, original), views

    def local_6(self, views):
        residual = self.additions[LOCAL_6](views.early)
        return self.head.local_logits([feature + residual for feature in views.projected])

    def structure_24(self, views):
        return self.head.structure_logits(views.shared + self.additions[STRUCTURE_24](views.late))

    def _layer_predictions(self, image, z0_stats):
        fixed, views = self.fixed_layers(image)
        local, structure = fixed.original
        local_6, structure_24 = self.local_6(views), self.structure_24(views)
        ratio = self.config['patch_ratio']
        reference = self.image_score(float(patch_score(local, ratio)[0]), fixed, z0_stats)
        image_6 = self.image_score(float(patch_score(local_6, ratio)[0]), fixed, z0_stats)
        yield 'frozen', reference, self.pixel_map((local, structure), fixed).numpy()
        yield LOCAL_6, image_6, self.pixel_map((local_6, structure), fixed).numpy()
        yield STRUCTURE_24, reference, self.pixel_map((local, structure_24), fixed).numpy()

    def evaluate(self, root, groups, out, stats):
        return self._evaluate_predictions(root, groups, out, ('frozen', LOCAL_6, STRUCTURE_24),
                                          lambda image: self._layer_predictions(image, stats['frozen']))
