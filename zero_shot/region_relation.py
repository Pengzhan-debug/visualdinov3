"""Add spatial evidence to F's frozen relation tokens for image-only training."""

from typing import NamedTuple, Optional

import torch
from torch import nn
import torch.nn.functional as F

from zero_shot.evidence import patch_score, standardize
from zero_shot.saf_full_model import fused_image_score
from zero_shot.shared_evidence import SharedEvidenceModel, propagate_base_map


CANDIDATE = 'region_relation'


def region_clues(local, structure, z0, calibration, structure_stats):
    """Return 4×4 aligned local peaks, structural coverage and VisualAD peaks."""
    def regions(value, pool):
        return pool(value, (4, 4)).flatten(2).transpose(1, 2)

    local_peak = standardize(regions(local, F.adaptive_max_pool2d), calibration['patch'])
    coverage = (structure > structure_stats['mean']).to(structure.dtype)
    coverage = regions(coverage, F.adaptive_avg_pool2d)
    z0_peak = standardize(regions(z0[None, None].to(local), F.adaptive_max_pool2d), calibration['z0'])
    return torch.cat((local_peak, coverage, z0_peak), dim=-1)


class ImageEvidence(NamedTuple):
    regions: torch.Tensor
    clues: torch.Tensor
    topk: float
    patch: float
    relation: Optional[float]


class RegionRelationModel(SharedEvidenceModel):
    def __init__(self, checkpoint, evidence, structure, checkpoint_sha, holdout, device, f_checkpoint):
        super().__init__(checkpoint, evidence, structure, checkpoint_sha, holdout, device)
        self.head.load_state_dict(torch.load(f_checkpoint, map_location='cpu'))
        self.head.requires_grad_(False).eval()
        self.evidence.requires_grad_(False).eval()
        self._init_clue_projection()

    def _init_clue_projection(self):
        if self.evidence.relation_grids != (4,):
            raise ValueError('Expected F’s 4×4 relation grid')
        projection = self.evidence.region_projection
        self.clue_projection = nn.Linear(3, projection.out_features, bias=False).to(projection.weight)
        nn.init.zeros_(self.clue_projection.weight)

    @torch.no_grad()
    def _image_evidence(self, image, *, reference=True):
        if hasattr(self.head, 'cross'):
            from zero_shot.cross_evidence import cross_inputs
            (feats, local, regions), (_, z0, topk) = cross_inputs(self, image)
        else:
            feats, local, regions = self._dino_inputs(image)
            _, z0, topk = next(self._z0(image, self.arms))
        if getattr(self.head, 'image_readouts', None) is not None:
            _, structure, image_local = self.head(local, with_image=True)
            logits = image_local, structure
        else:
            logits = self.head(local)
        clues = region_clues(*logits, z0, self.calibration, self.structure_stats['pixel'])
        patch = standardize(float(patch_score(logits[0], self.config['patch_ratio'])[0]), self.calibration['patch'])
        relation = None
        if reference:
            relation = standardize(float(self.evidence.relation_score(regions)[0]), self.calibration['relation'])
        return ImageEvidence(regions, clues, topk, patch, relation), logits, z0, feats[-1]

    def source_evidence(self, image):
        item, _, _, _ = self._image_evidence(image)
        return item._replace(regions=item.regions.cpu(), clues=item.clues.cpu())

    def reference_score(self, item):
        return fused_image_score(item.topk, self.calibration['z0'], item.patch, item.relation)

    def _relation(self, regions, clues):
        return self.evidence.relation_score(regions, token_residual=self.clue_projection(clues))

    @torch.no_grad()
    def adapted_score(self, item):
        device = self.scorer.device
        relation = float(self._relation(item.regions.to(device), item.clues.to(device))[0])
        relation = standardize(relation, self.calibration['relation'])
        return fused_image_score(item.topk, self.calibration['z0'], item.patch, relation)

    def training_scores(self, items):
        device = self.scorer.device
        regions = torch.cat([item.regions for item in items]).to(device)
        clues = torch.cat([item.clues for item in items]).to(device)
        topk = torch.tensor([item.topk for item in items], device=device, dtype=torch.float64)
        patch = torch.tensor([item.patch for item in items], device=device, dtype=torch.float64)
        relation = standardize(self._relation(regions, clues).double(), self.calibration['relation'])
        return fused_image_score(topk, self.calibration['z0'], patch, relation)

    def _relation_predictions(self, image, *, reference=True, visualad=False):
        item, logits, z0, last = self._image_evidence(image, reference=reference)
        if visualad:
            yield 'visualad', item.topk, z0.numpy()
        amap = self.pixel_map_from_propagated(logits, propagate_base_map(z0, last)).numpy()
        if reference:
            yield 'frozen', self.reference_score(item), amap
        yield CANDIDATE, self.adapted_score(item), amap

    def evaluate(self, root, groups, out, stats, *, audit_fpr=True):
        return self._evaluate_predictions(root, groups, out, ('frozen', CANDIDATE), self._relation_predictions,
                                          shared_maps=True, audit_fpr=audit_fpr)

    def evaluate_transfer(self, root, groups, out, *, pixel_size=None):
        return self._evaluate_predictions(root, groups, out, (CANDIDATE,),
                                          lambda image: self._relation_predictions(image, reference=False),
                                          pixel_size=pixel_size)
