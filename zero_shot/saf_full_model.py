"""Shared inference for the three SAF arms of the fixed 12+18 model."""

from hashlib import sha256
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

from utils.scoring import reduce_anomaly_map
from zero_shot.dino_extractor import DINOExtractor
from zero_shot.evidence import patch_score, prepare_features, resize_logits, standardize
from zero_shot.graph import build_edges, propagate_map
from zero_shot.iterate import _evidence_settings, _restore_head
from zero_shot.metrics import pixel_metrics, sample_metrics, summarize
from zero_shot.region_audit import matched_fpr_audit
from zero_shot.saf_boundary import _dataset, _load
from zero_shot.structural_map import load_structural_map
from zero_shot.train_evidence import _training_split


def fused_image_score(topk, stats, patch, relation):
    return standardize(topk, stats) + 0.25 * patch + 0.25 * relation


def add_pixel_evidence(propagated, local_map, structural_map):
    return propagated + 0.5 * local_map + 0.5 * structural_map


def fused_pixel_map(z0, edges, local_map, structural_map):
    return add_pixel_evidence(propagate_map(z0, *edges, alpha=0.3), local_map, structural_map)


class FullModelArms:
    def __init__(self, checkpoint, outputs, evidence_path, structure_path, checkpoint_sha, holdout, device):
        self.scorer = _load(checkpoint, device)
        self.arms = {'frozen': self.scorer.layer_transforms}
        for name, path in outputs.items():
            self.arms[name] = self.scorer._load_layer_transforms(torch.load(path, map_location='cpu'))
        artifact = torch.load(evidence_path, map_location='cpu')
        profile = _evidence_settings(artifact, checkpoint_sha)
        self.config = artifact['config']
        self.calibration = artifact['calibration']
        self.calibration_count = artifact['calibration_count']
        # Relation checkpoints inherit the evidence run's config, whose holdout is empty;
        # the actual holdout is recorded with the relation training.
        recorded_holdout = artifact.get('relation_training', artifact)['holdout_classes']
        layers = self.scorer.features_list
        if (profile['layers'] != list(layers) or profile['image_size'] != self.scorer.image_size
                or self.config['patch_input'] != 'dino' or set(recorded_holdout) != set(holdout)):
            raise ValueError('Expected the recorded DINO-only evidence head and VisA holdout')
        self.evidence = _restore_head(artifact, device)
        self.structure, self.structure_stats, _ = load_structural_map(
            structure_path, profile, device, audit_classes=holdout)
        if tuple(self.structure.layers) != (12, 18):
            raise ValueError('Expected the deployed 12+18 structural map head')
        self.dino = DINOExtractor(layers=layers, device=device)

    def _z0(self, image, arms, *, encoded=None):
        if encoded is None:
            encoded = self.scorer.encode_layers(image)
        for name, transforms in arms.items():
            layers = [amap[0].cpu() for _, amap, _ in self.scorer.layer_predictions(encoded, transforms)]
            z0 = self.scorer.z0(layers, mode='sum')
            yield name, z0, float(reduce_anomaly_map(z0, mode='topk_mean', topk_ratio=0.01))

    def calibration_entries(self, manifest):
        cfg = self.config
        _, entries = _training_split(manifest, set(cfg['holdout_classes']), cfg['calibration_per_class'],
                                     random.Random(cfg['seed']))
        if len(entries) != self.calibration_count:
            raise ValueError('The VisA calibration split differs from the archived evidence head')
        return entries

    @torch.no_grad()
    def z0_statistics(self, source_root, entries, arms):
        scores = {name: [] for name in arms}
        for item in _dataset(self.scorer, source_root, entries):
            for name, _, score in self._z0(item['img'].unsqueeze(0), arms):
                scores[name].append(score)
        stats = {}
        for name, values in scores.items():
            values = torch.tensor(values)
            if not torch.isfinite(values).all():
                raise ValueError(f'Non-finite VisA calibration scores in {name}')
            stats[name] = {'mean': float(values.mean()), 'std': float(values.std(unbiased=False).clamp_min(1e-3))}
        return stats

    def calibrate(self, source_root, manifest):
        entries = self.calibration_entries(manifest)
        stats = self.z0_statistics(source_root, entries, self.arms)
        archived = self.calibration['z0']
        reproduced = {key: math.isclose(value, archived[key], rel_tol=1e-5, abs_tol=1e-6)
                      for key, value in stats['frozen'].items()}
        return {'paths': [entry['img_path'] for entry in entries], 'recomputed_z0': stats,
                'used_z0': {**stats, 'frozen': archived}, 'frozen_calibration_reproduced': all(reproduced.values())}

    @torch.no_grad()
    def _dino_inputs(self, image):
        feats = self.dino.extract(image)
        local, regions = prepare_features({}, feats, self.scorer.features_list, self.config['patch_layers'],
                                          'dino', self.evidence.relation_grids)
        return feats, local, regions

    @torch.no_grad()
    def _dino_evidence(self, image):
        feats, local, regions = self._dino_inputs(image)
        logits = self.evidence.patch_map(local)
        p = standardize(float(patch_score(logits, self.config['patch_ratio'])[0]), self.calibration['patch'])
        q = standardize(float(self.evidence.relation_score(regions)[0]), self.calibration['relation'])
        return feats, logits, p, q

    @torch.no_grad()
    def frozen_evidence(self, image):
        """Compute the shared DINO scores, pixel residuals and graph for one image."""
        feats, logits, p, q = self._dino_evidence(image)
        structure = self.structure(feats, self.scorer.features_list)
        edges = build_edges(feats[-1], k=8, window=5)
        shape = (self.scorer.image_size, self.scorer.image_size)
        local_map = standardize(resize_logits(logits, shape)[0, 0].cpu(), self.calibration['pixel'])
        structural_map = standardize(resize_logits(structure, shape)[0, 0].cpu(),
                                     self.structure_stats['pixel']).clamp_min(0)
        return p, q, (edges, local_map, structural_map)

    def _predictions(self, image, stats):
        p, q, pixel_evidence = self.frozen_evidence(image)
        for name, z0, score in self._z0(image, self.arms):
            image_score = fused_image_score(score, stats[name], p, q)
            amap = fused_pixel_map(z0, *pixel_evidence)
            yield name, image_score, amap.numpy()

    def evaluate(self, root, groups, out, stats):
        return self._evaluate_predictions(root, groups, out, self.arms, lambda image: self._predictions(image, stats))

    @torch.no_grad()
    def _evaluate_predictions(self, root, groups, out, names, predict, *, shared_maps=False, pixel_size=None,
                              audit_fpr=True):
        has_baseline = 'frozen' in names
        map_names = ('frozen',) if shared_maps else names
        per_class = {}
        native_size = self.scorer.image_size
        size = native_size if pixel_size is None else pixel_size
        if not 1 <= size <= native_size:
            raise ValueError(f'Pixel metric grid size must be in [1, {native_size}]')
        metric_grid = (size, size)
        reduce_grid = size != native_size
        with TemporaryDirectory(prefix='full-saf-maps-', dir=out) as tmp:
            cache = []
            for cls, entries in sorted(groups.items()):
                ds = _dataset(self.scorer, root, entries)
                masks = np.empty((len(ds), *metric_grid), dtype=bool)
                maps = {name: np.empty(masks.shape, dtype=np.float32) for name in map_names}
                hashes = {name: sha256() for name in names} if shared_maps else {}
                diag = []
                for i, item in enumerate(ds):
                    mask = item['img_mask']
                    if reduce_grid:
                        mask = F.adaptive_max_pool2d(mask, metric_grid)
                    masks[i] = mask[0].numpy() > 0.5
                    scores = {}
                    for name, score, amap in predict(item['img'].unsqueeze(0)):
                        if reduce_grid:
                            amap = F.adaptive_avg_pool2d(torch.from_numpy(amap)[None], metric_grid)[0].numpy()
                        if name in maps:
                            maps[name][i] = amap
                        if shared_maps:
                            hashes[name].update(np.ascontiguousarray(amap, dtype=np.float32))
                        scores[name] = score
                    diag.append({'path': entries[i]['img_path'], 'label': int(item['anomaly']), 'scores': scores})
                metrics = {}
                labels = [row['label'] for row in diag]
                pixels = {name: pixel_metrics(masks, values, pro_mode='visualad') for name, values in maps.items()}
                for name in names:
                    pixel = pixels['frozen' if shared_maps else name]
                    image = sample_metrics(labels, [row['scores'][name] for row in diag])
                    metrics[name] = {**{f'px_{key}': value for key, value in pixel.items()},
                                     **{f'smp_{key}': value for key, value in image.items()}}
                per_class[cls] = {'metrics': metrics, 'diag': diag}
                if has_baseline:
                    per_class[cls]['frozen_map_sha256'] = sha256(maps['frozen']).hexdigest()
                if shared_maps:
                    digests = {name: checksum.hexdigest() for name, checksum in hashes.items()}
                    if any(value != per_class[cls]['frozen_map_sha256'] for value in digests.values()):
                        raise ValueError(f'Expected the same final pixel heatmaps for {cls}')
                    per_class[cls]['map_sha256'] = digests
                if has_baseline and audit_fpr:
                    path = Path(tmp) / f'{len(cache)}.npz'
                    np.savez(path, masks=masks, **maps)
                    cache.append(path)
                elif not shared_maps:
                    per_class[cls]['map_sha256'] = {name: sha256(values).hexdigest() for name, values in maps.items()}
                print(f'Full-model evaluation {cls} ({len(ds)} images)', flush=True)
            audits = {name: matched_fpr_audit(cache, [0.01, 0.04], reference_key='frozen',
                                              candidate_key='frozen' if shared_maps else name)
                      for name in names if cache and name != 'frozen'}
        means = {name: summarize([row['metrics'][name] for row in per_class.values()]) for name in names}
        return {'means': means, 'per_class': per_class, 'matched_fpr_vs_frozen': audits}
