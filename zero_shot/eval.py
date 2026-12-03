"""Single-image evaluation for the bank-free six-group study.

Every image is scored independently: no memory, no test-stream bank, no
cross-image aggregation. The original top-1% of Z0 remains the default
image-level score. Optional alternatives use only current-image features.

Variants (see ``ZERO_SHOT_EXPERIMENT_PLAN.md`` section 4)::

    a0  Z0                       (CLIP baseline, no propagation)
    a1  prop(Z0)                 (fixed graph propagation)
    a2  gate(Z0)                 (learned gate on Z0)
    b0  Z1 = Z0 + delta          (DINO local correction)
    b1  prop(Z1)                 (fixed propagation on Z1)
    b2  gate(Z1)                 (learned gate on Z1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from utils.transforms import get_transform
from utils.scoring import reduce_anomaly_map
from zero_shot.graph import build_edges, fixed_map, propagate, propagate_map
from zero_shot.image_scoring import (
    IMAGE_HEAD_MODES, add_scoring_args, feature_vector, linear_score, pool_scores,
    scoring_profile, validate_scoring_args,
)
from zero_shot.metrics import pixel_metrics, sample_metrics
from zero_shot.manifest import ManifestDataset, build_target_manifest, load_manifest
from zero_shot.scorer import CLIPScorer


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--head_ckpt', default=None, help='Stage-2 head (needed for b*)')
    p.add_argument('--gate_ckpt', default=None, help='Stage-3 gate (needed for a2/b2)')
    p.add_argument('--target_root', required=True)
    p.add_argument('--manifest', default=None, help='prebuilt target manifest json')
    p.add_argument('--split', default='eval', choices=['eval', 'val'],
                   help='Use val with a source manifest to select the experiment configuration')
    p.add_argument('--variant', default='a0', choices=['a0', 'a1', 'a2', 'b0', 'b1', 'b2'])
    add_scoring_args(p)
    p.add_argument('--image_score', default='z0_topk',
                   choices=('z0_topk', 'final_topk', 'final_region_peak', 'evidence', *IMAGE_HEAD_MODES))
    p.add_argument('--image_head', help='Source-fitted image_head.json from train_image_head.py')
    p.add_argument('--evidence_ckpt', help='Source-trained evidence.pth from train_evidence.py')
    p.add_argument('--patch_weight', type=float, default=0.0)
    p.add_argument('--relation_weight', type=float, default=0.0)
    p.add_argument('--alternate_evidence_ckpt', help='Same-fold random-negative relation checkpoint')
    p.add_argument('--relation_mix', type=float, default=1.0,
                   help='Fraction of the primary relation score in the image score blend')
    p.add_argument('--pixel_weight', type=float, default=0.0)
    p.add_argument('--window_weight', type=float, default=0.0,
                   help='Fraction of the window residual in the pixel residual blend')
    p.add_argument('--window_calibration', help='Window residual statistics from source training normals')
    p.add_argument('--structure_ckpt', help='Dense structural map head and its source calibration')
    p.add_argument('--structure_image_weight', type=float, default=0.0)
    p.add_argument('--structure_pixel_weight', type=float, default=0.0)
    p.add_argument('--audit_structure_pairs', action='store_true',
                   help='Score held-out source normal images with deterministic structural edits')
    p.add_argument('--pixel_gate_strength', type=float, default=0.0,
                   help='Attenuate unsupported positive pixel residuals by up to this fraction')
    p.add_argument('--oracle_boundary', action='store_true', help='Source validation only; block annotated cross-mask edges')
    regions = p.add_mutually_exclusive_group()
    regions.add_argument('--calibrate_regions', action='store_true', help='Fit region thresholds on source validation normals')
    regions.add_argument('--region_thresholds', help='Source results.json with region thresholds')
    p.add_argument('--audit_calibrated_regions', action='store_true',
                   help='Audit source regions with the thresholds fitted during the same evaluation')
    p.add_argument('--matched_fpr', type=float, nargs='+',
                   help='Offline region diagnostics at matched background FPRs')
    p.add_argument('--matched_fpr_reference', choices=('no_residual', 'ungated'), default='no_residual',
                   help='Compare to zero residual or to the unmodified full-image residual at the same weight')
    p.add_argument('--visualad_baseline', action='store_true',
                   help='Use the official VisualAD map smoothing and top-1%% rule with variant a0')
    p.add_argument('--score_ablation', action='store_true', help='Report alternate image scores from the same forward')
    p.add_argument('--map_digest', action='store_true', help='Record a pixel map checksum per class')
    p.add_argument('--pro_mode', default='fixed', choices=['fixed', 'visualad'])
    p.add_argument('--classes', nargs='*', default=None)
    p.add_argument('--limit_per_class', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--shuffle_check', action='store_true')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    validate_scoring_args(p, args)
    if args.propagation != 'replace' and args.variant not in ('a1', 'b1'):
        p.error('--propagation is available for a1/b1')
    if args.split == 'val' and not args.manifest:
        p.error('--split val requires a source --manifest')
    if args.image_score in IMAGE_HEAD_MODES and not args.image_head:
        p.error('--image_score regional/joint requires --image_head')
    if args.image_head and args.variant != 'a1':
        p.error('--image_head is trained for a1')
    if args.variant.startswith('b') and not args.head_ckpt:
        p.error('b0/b1/b2 require --head_ckpt')
    if args.variant in ('a2', 'b2') and not args.gate_ckpt:
        p.error('a2/b2 require --gate_ckpt')
    weights = (args.patch_weight, args.relation_weight, args.pixel_weight)
    if any(not math.isfinite(w) or w < 0 for w in weights):
        p.error('Evidence weights must be finite and non-negative')
    if (args.image_score == 'evidence' or any(weights)) and not args.evidence_ckpt:
        p.error('Evidence scoring and weights require --evidence_ckpt')
    if not 0 <= args.pixel_gate_strength <= 1 or (args.pixel_gate_strength and not args.pixel_weight):
        p.error('--pixel_gate_strength must be in [0, 1] and needs a positive pixel weight when enabled')
    if not 0 <= args.window_weight <= 1 or (args.window_weight and
            (not args.pixel_weight or not args.window_calibration or args.pixel_gate_strength)):
        p.error('--window_weight must be in [0, 1] and needs pixel weight, window calibration and no pixel gate')
    if not 0 <= args.relation_mix <= 1 or (args.relation_mix < 1 and
            (not args.alternate_evidence_ckpt or not args.relation_weight or args.image_score != 'evidence')):
        p.error('--relation_mix must be in [0, 1] and needs an alternate head and evidence image scoring when below 1')
    structure_weights = (args.structure_image_weight, args.structure_pixel_weight)
    if any(not math.isfinite(w) or w < 0 for w in structure_weights):
        p.error('Structural weights must be finite and non-negative')
    if (any(structure_weights) or args.audit_structure_pairs) and not args.structure_ckpt:
        p.error('Structural weights and audits require --structure_ckpt')
    if args.structure_ckpt and (args.image_score != 'evidence' or args.variant != 'a1'):
        p.error('--structure_ckpt requires A1 and evidence image scoring')
    if args.audit_structure_pairs and (args.split != 'val' or not args.classes or not args.score_ablation):
        p.error('--audit_structure_pairs requires a source validation split, explicit classes and --score_ablation')
    if args.evidence_ckpt and args.variant not in ('a0', 'a1'):
        p.error('--evidence_ckpt is supported with a0/a1')
    if args.image_score == 'evidence' and not (args.patch_weight or args.relation_weight):
        p.error('--image_score evidence requires a nonzero patch or relation weight')
    if (args.oracle_boundary or args.calibrate_regions) and args.split != 'val':
        p.error('Oracle and region calibration are available on the source validation split only')
    if args.audit_calibrated_regions and not args.calibrate_regions:
        p.error('--audit_calibrated_regions requires --calibrate_regions')
    if args.oracle_boundary and (args.variant != 'a1' or args.propagation not in ('replace', 'residual')):
        p.error('--oracle_boundary requires a1 with replace or residual propagation')
    if args.matched_fpr and (not args.pixel_weight or any(not 0 < fpr < 1 for fpr in args.matched_fpr)):
        p.error('--matched_fpr needs a positive pixel weight and FPRs in (0, 1)')
    if args.matched_fpr_reference == 'ungated' and not args.matched_fpr:
        p.error('--matched_fpr_reference ungated requires --matched_fpr')
    if args.visualad_baseline and (args.variant != 'a0' or args.evidence_ckpt or args.legacy_ln_post
                                   or args.z0_mode != 'sum' or args.topk_ratio != 0.01
                                   or args.image_score != 'z0_topk'):
        p.error('--visualad_baseline uses a0, restored LayerNorm, sum fusion and Top 1% of the smoothed map')
    return args


def _grouped(entries, classes, limit):
    groups = {}
    for e in entries:
        c = e['cls_name']
        if classes is not None and c not in classes:
            continue
        groups.setdefault(c, []).append(e)
    if limit > 0:
        out = {}
        for c, v in groups.items():
            normals = [e for e in v if int(e['anomaly']) == 0]
            anomaly = [e for e in v if int(e['anomaly']) != 0]
            half = max(1, limit // 2)
            out[c] = normals[:half] + anomaly[:limit - half]
        groups = out
    return groups


def main():
    a = _parse()
    os.makedirs(a.out, exist_ok=True)
    if a.audit_calibrated_regions or a.matched_fpr:
        with TemporaryDirectory(prefix='region-maps-', dir=a.out) as cache:
            evaluate(a, region_cache=Path(cache))
    else:
        evaluate(a)


def evaluate(a, region_cache=None):
    manifest_path = a.manifest
    if manifest_path is None:
        manifest_path = os.path.join(a.out, 'target_manifest.json')
        build_target_manifest(a.target_root, manifest_path)
    manifest = load_manifest(manifest_path)
    if a.split not in manifest:
        raise ValueError(f'No {a.split!r} split in {manifest_path}')
    if (a.oracle_boundary or a.calibrate_regions or a.audit_structure_pairs) and manifest.get('source') is not True:
        raise ValueError('Oracle, structure audits and region calibration require a source manifest')

    scorer = CLIPScorer(a.checkpoint, device=a.device, restore_ln_post=not a.legacy_ln_post)
    if a.visualad_baseline:
        from scipy.ndimage import gaussian_filter

        if not scorer.restored_ln_post:
            raise ValueError('The official VisualAD checkpoint must provide the trained LayerNorm')
    size = scorer.image_size
    preprocess, target_transform = get_transform(SimpleNamespace(image_size=size), mask_nearest=True)
    groups = _grouped(manifest[a.split], a.classes, a.limit_per_class)
    if not any(groups.values()):
        raise ValueError(f'No images selected from {manifest_path}')

    image_heads = {}
    if a.image_head:
        with open(a.image_head, encoding='utf-8') as handle:
            artifact = json.load(handle)
        profile = scoring_profile(a, scorer)
        mismatch = [key for key in profile if artifact['profile'].get(key) != profile[key]]
        if mismatch:
            raise ValueError('Image head was trained with different settings: ' + ', '.join(mismatch))
        image_heads = artifact['heads']

    evidence = alternate = structure = None
    if a.evidence_ckpt:
        from zero_shot.evidence import (
            PatchRelationHead, evidence_profile, gate_positive_residual, patch_score, prepare_features,
            resize_logits, standardize,
        )
        artifact = torch.load(a.evidence_ckpt, map_location='cpu')
        if artifact['profile'] != evidence_profile(a, scorer):
            raise ValueError('Evidence head was trained with a different base checkpoint or scoring configuration')
        evidence = PatchRelationHead(**artifact['model']).to(a.device)
        evidence.load_state_dict(artifact['state_dict'])
        evidence.eval()
        evidence_cfg = artifact['config']
        calibration = artifact['calibration']
        if a.structure_ckpt:
            from zero_shot.structural_map import STRUCTURE_OPERATIONS, load_structural_map, structure_edit

            structure, structure_stats, structure_ratio = load_structural_map(
                a.structure_ckpt, artifact['profile'], a.device,
                audit_classes=a.classes if a.audit_structure_pairs else ())
        if a.window_weight:
            from zero_shot.window_residual import load_window_calibration, window_logits

            if evidence_cfg['patch_input'] != 'dino':
                raise ValueError('Window inference requires a DINO local head')
            window_stats = load_window_calibration(a.window_calibration, artifact['profile'], a.evidence_ckpt)
            patch_indices = [list(scorer.features_list).index(layer) for layer in evidence_cfg['patch_layers']]
        if a.relation_mix < 1:
            alternate_artifact = torch.load(a.alternate_evidence_ckpt, map_location='cpu')
            if (alternate_artifact['profile'] != artifact['profile']
                    or alternate_artifact['model'] != artifact['model']):
                raise ValueError('The alternate relation head must share the evidence architecture and profile')
            alternate = PatchRelationHead(**alternate_artifact['model']).to(a.device)
            alternate.load_state_dict(alternate_artifact['state_dict'])
            alternate.eval()
            alternate_stats = alternate_artifact['calibration']['relation']

    need_dino = a.variant != 'a0' or evidence is not None
    dino = None
    if need_dino:
        from zero_shot.dino_extractor import DINOExtractor
        from zero_shot.gate import edge_features
        dino = DINOExtractor(layers=scorer.features_list, device=a.device)

    if a.oracle_boundary:
        from zero_shot.gate import edge_labels, mask_to_grid

    region_audit = None
    calibration_maps = {'baseline': [], 'candidate': []}
    if a.region_thresholds:
        from zero_shot.region_audit import RegionAudit

        with open(a.region_thresholds, encoding='utf-8') as handle:
            source = json.load(handle)
        keys = ('variant', 'propagation', 'alpha', 'topk', 'window', 'dino_layer', 'z0_mode',
                'oracle_boundary', 'pixel_weight', 'checkpoint', 'head_ckpt', 'gate_ckpt')
        if a.pixel_weight:
            keys += ('evidence_ckpt',)
        if (source['config'].get('split') != 'val'
                or source['config'].get('restored_ln_post') != scorer.restored_ln_post
                or source['config'].get('visualad_baseline', False) != a.visualad_baseline
                or source['config'].get('pixel_gate_strength', 0.0) != a.pixel_gate_strength
                or source['config'].get('window_weight', 0.0) != a.window_weight
                or (a.window_weight and source['config'].get('window_calibration') != a.window_calibration)
                or source['config'].get('structure_pixel_weight', 0.0) != a.structure_pixel_weight
                or (a.structure_pixel_weight and source['config'].get('structure_ckpt') != a.structure_ckpt)
                or any(source['config'].get(key) != getattr(a, key) for key in keys)):
            raise ValueError('Region thresholds must come from source validation with the same pixel configuration')
        thresholds = source['region_thresholds']
        if not all(math.isfinite(thresholds[key]) for key in calibration_maps):
            raise ValueError('Region thresholds must be finite')
        region_audit = RegionAudit(thresholds)

    head = None
    if a.variant.startswith('b'):
        from zero_shot.correction import LocalCorrectionHead
        ck = torch.load(a.head_ckpt, map_location=a.device)
        cfg = ck['config']
        head = LocalCorrectionHead(clip_dim=cfg['clip_dim'], layers=cfg['layers'],
                                   proj_dim=cfg['proj_dim'], hidden=cfg['hidden']).to(a.device)
        head.load_state_dict(ck['state_dict'])
        head.dino_layers = cfg['dino_layers']
        head.eval()

    gate = None
    if a.variant in ('a2', 'b2'):
        from zero_shot.gate import EdgeGateMLP
        gck = torch.load(a.gate_ckpt, map_location=a.device)
        gate = EdgeGateMLP(in_dim=gck['config']['in_dim'], hidden=gck['config']['hidden']).to(a.device)
        gate.load_state_dict(gck['state_dict'])
        gate.eval()

    def gated_map(z, feats):
        li = a.dino_layer if a.dino_layer >= 0 else len(feats) + a.dino_layer
        idx, aff, grid = build_edges(feats[li], k=a.topk, window=a.window)
        h, w = grid
        z_grid = F.interpolate(z.float()[None, None].to(a.device), size=(h, w),
                               mode='bilinear', align_corners=False)[0, 0].reshape(-1)
        ef = edge_features(feats, scorer.features_list, idx, z_grid, grid)
        g = gate(ef)
        out = propagate(z_grid, idx, aff, alpha=a.alpha, gate=g).view(1, 1, h, w)
        return F.interpolate(out, size=(size, size), mode='bilinear', align_corners=False)[0, 0].cpu()

    def evidence_predictions(out, feats):
        local, regions = prepare_features(out, feats, scorer.features_list, evidence_cfg['patch_layers'],
                                          evidence_cfg['patch_input'], evidence.relation_grids)
        logits = evidence.patch_map(local)
        local_score = standardize(float(patch_score(logits, evidence_cfg['patch_ratio'])[0]), calibration['patch'])
        relation = standardize(float(evidence.relation_score(regions)[0]), calibration['relation'])
        base_score = standardize(out['score'], calibration['z0'])
        scores = {}
        if alternate is not None:
            other = standardize(float(alternate.relation_score(regions)[0]), alternate_stats)
            scores['relation_primary'] = relation
            scores['relation_alternate'] = other
            relation = a.relation_mix * relation + (1 - a.relation_mix) * other
        scores.update({
            'patch_evidence': local_score, 'relation_evidence': relation,
            'evidence': base_score + a.patch_weight * local_score + a.relation_weight * relation,
        })
        structure_logits = None
        if structure is not None:
            structure_logits = structure(feats, scorer.features_list)
            structural_score = standardize(float(patch_score(structure_logits, structure_ratio)[0]),
                                           structure_stats['image'])
            scores['structure_evidence'] = structural_score
            scores['evidence_baseline'] = scores['evidence']
            scores['evidence'] += a.structure_image_weight * structural_score
        return logits, structure_logits, scores

    per_class = {}
    for cls, cls_entries in groups.items():
        if not cls_entries:
            continue
        ds = ManifestDataset(a.target_root, cls_entries, preprocess, target_transform,
                             return_original=bool(a.window_weight))
        maps, masks, scores, labels, paths = [], [], [], [], []
        base_maps = []
        reference_maps = []
        score_components = {}
        structure_pairs = []
        order = list(range(len(ds)))
        if a.shuffle_check:
            random.Random(0).shuffle(order)
        for i in order:
            item = ds[i]
            image = item['img'].unsqueeze(0)
            mask = item['img_mask']
            mask = mask.reshape(size, size).numpy() if torch.is_tensor(mask) else np.zeros((size, size))
            mask = mask > 0.5
            out = scorer.predict(image, z0_mode=a.z0_mode, topk_ratio=a.topk_ratio)
            score, z = out['score'], out['map']
            if a.visualad_baseline:
                z = torch.from_numpy(gaussian_filter(z.numpy(), sigma=4))
                score = float(reduce_anomaly_map(z, topk_ratio=a.topk_ratio))
                out = {**out, 'score': score, 'map': z}
            feats = dino.extract(image) if need_dino else None

            with torch.no_grad():
                if a.variant.startswith('b'):
                    delta = head(out['grids'], feats, head.dino_layers, size)[0, 0].cpu()
                    z = z + delta
                if a.oracle_boundary:
                    feat = feats[a.dino_layer]
                    idx, aff, grid = build_edges(feat, k=a.topk, window=a.window)
                    mask_grid = mask_to_grid(torch.from_numpy(mask).to(idx.device), grid)
                    gate_mask = (edge_labels(mask_grid, idx) != 0).float()
                    z = propagate_map(z, idx, aff, grid, alpha=a.alpha, gate=gate_mask,
                                      residual=a.propagation == 'residual')
                elif a.variant in ('a1', 'b1'):
                    z = fixed_map(z, feats[a.dino_layer], mode=a.propagation,
                                  alpha=a.alpha, k=a.topk, window=a.window)
                elif a.variant in ('a2', 'b2'):
                    z = gated_map(z, feats)

                reference = z
                evidence_scores = {}
                if evidence is not None:
                    logits, structure_logits, evidence_scores = evidence_predictions(out, feats)
                    if a.pixel_weight:
                        correction = standardize(resize_logits(logits, z.shape)[0, 0].cpu(), calibration['pixel'])
                        if a.matched_fpr_reference == 'ungated':
                            reference = z + a.pixel_weight * correction
                        if a.pixel_gate_strength:
                            patch_residual = standardize(logits, calibration['pixel'])
                            correction = gate_positive_residual(correction, patch_residual, feats[-1], a.pixel_gate_strength)
                        if a.window_weight:
                            raw_windows = window_logits(item['original_img'], preprocess, dino, evidence,
                                                        patch_indices, z.shape)
                            correction = (1 - a.window_weight) * correction + a.window_weight * standardize(
                                raw_windows, window_stats)
                        z = z + a.pixel_weight * correction
                    if a.structure_pixel_weight:
                        dense = resize_logits(structure_logits, z.shape)[0, 0].cpu()
                        residual = standardize(dense, structure_stats['pixel']).clamp_min(0)
                        z = z + a.structure_pixel_weight * residual
                    if a.audit_structure_pairs and int(item['anomaly']) == 0:
                        seed = 'structure-audit-v1:' + cls_entries[i]['img_path']
                        rng = random.Random(seed)
                        for operation in STRUCTURE_OPERATIONS:
                            edited, edit_mask = structure_edit(item['img'], feats[-1], operation, rng, grid=5)
                            if edit_mask.sum().item() < 64:
                                continue
                            edited = edited.unsqueeze(0)
                            clip_out = scorer.predict(edited, z0_mode=a.z0_mode, topk_ratio=a.topk_ratio)
                            _, _, edited_scores = evidence_predictions(clip_out, dino.extract(edited))
                            structure_pairs.append({
                                'path': item['img_path'], 'operation': operation,
                                'evidence_baseline': edited_scores['evidence_baseline'],
                                'structure_evidence': edited_scores['structure_evidence'],
                            })

                if a.matched_fpr:
                    reference_maps.append(reference.numpy())

            if a.score_ablation or a.image_score != 'z0_topk':
                components = pool_scores(out, z, a.region_window, diagnostics=a.score_ablation)
                components['final_topk'] = float(reduce_anomaly_map(z, topk_ratio=a.topk_ratio))
                components.update(evidence_scores)
                for mode, fit in image_heads.items():
                    if a.score_ablation or mode == a.image_score:
                        cls_token = out['cls_token'] if mode == 'joint' else None
                        components[mode] = linear_score(fit, feature_vector(components, cls_token))
                score = components[a.image_score]
                if a.score_ablation:
                    score_components[item['img_path']] = components

            maps.append(z.numpy())
            masks.append(mask)
            if a.calibrate_regions and int(item['anomaly']) == 0:
                calibration_maps['baseline'].append(out['map'][::4, ::4].numpy().copy())
                calibration_maps['candidate'].append(z[::4, ::4].numpy().copy())
            if region_audit is not None:
                region_audit.update(mask, out['map'].numpy(), maps[-1])
            if a.audit_calibrated_regions:
                base_maps.append(out['map'].numpy())
            scores.append(score)
            labels.append(int(item['anomaly']))
            paths.append(item['img_path'])

        masks_array, maps_array = np.stack(masks), np.stack(maps)
        pm = pixel_metrics(masks_array, maps_array, pro_mode=a.pro_mode)
        if a.map_digest:
            pm['map_sha256'] = hashlib.sha256(np.ascontiguousarray(maps_array)).hexdigest()
        if region_cache is not None:
            cached_maps = {'masks': masks_array, 'candidate': maps_array}
            if a.audit_calibrated_regions:
                cached_maps['baseline'] = np.stack(base_maps)
            if a.matched_fpr:
                cached_maps['reference'] = np.stack(reference_maps)
            np.savez(region_cache / f'{len(per_class)}.npz', **cached_maps)
            del cached_maps
        del masks_array, maps_array
        sm = sample_metrics(labels, scores)
        diag = sorted(zip(paths, scores, [float(np.asarray(m).sum()) for m in maps], labels))
        per_class[cls] = {
            **pm, **{'sample_' + k: v for k, v in sm.items()}, 'n': len(labels),
            'diag': [{'path': p, 'score': s, 'map_sum': ms, 'label': lb}
                     for p, s, ms, lb in diag],
        }
        if a.score_ablation:
            ordered = [score_components[path] for path in paths]
            per_class[cls]['image_score_ablation'] = {
                name: sample_metrics(labels, [row[name] for row in ordered]) for name in ordered[0]
            }
            for row in per_class[cls]['diag']:
                row['score_components'] = score_components[row['path']]
        if a.audit_structure_pairs:
            per_class[cls]['structure_pairs'] = structure_pairs
        print(f"[{a.variant}] {cls}: pixel {pm['auroc']*100:.1f}/{pm['f1']*100:.1f}/"
              f"{pm['ap']*100:.1f}/{pm['aupro']*100:.1f}  "
              f"sample {sm['auroc']*100:.1f}/{sm['f1']*100:.1f}/{sm['ap']*100:.1f}  n={len(labels)}")

    mean = {
        'px_auroc': float(np.mean([d['auroc'] for d in per_class.values()])),
        'px_f1': float(np.mean([d['f1'] for d in per_class.values()])),
        'px_ap': float(np.mean([d['ap'] for d in per_class.values()])),
        'px_aupro': float(np.mean([d['aupro'] for d in per_class.values()])),
        'smp_auroc': float(np.mean([d['sample_auroc'] for d in per_class.values()])),
        'smp_f1': float(np.mean([d['sample_f1'] for d in per_class.values()])),
        'smp_ap': float(np.mean([d['sample_ap'] for d in per_class.values()])),
    }
    print(f"MEAN[{a.variant}] px {mean['px_auroc']*100:.1f}/{mean['px_f1']*100:.1f}/"
          f"{mean['px_ap']*100:.1f}/{mean['px_aupro']*100:.1f}  "
          f"smp {mean['smp_auroc']*100:.1f}/{mean['smp_f1']*100:.1f}/{mean['smp_ap']*100:.1f}")

    results = {'config': {**vars(a), 'restored_ln_post': scorer.restored_ln_post, 'image_size': size},
               'mean': mean, 'per_class': per_class}
    if a.calibrate_regions:
        if not calibration_maps['baseline']:
            raise ValueError('Region threshold calibration requires normal source validation images')
        results['region_thresholds'] = {
            **{key: float(np.quantile(np.stack(maps), 0.99)) for key, maps in calibration_maps.items()},
            'normal_images': len(calibration_maps['baseline']), 'quantile': 0.99,
        }
        if a.audit_calibrated_regions:
            from zero_shot.region_audit import RegionAudit

            region_audit = RegionAudit(results['region_thresholds'])
            for path in sorted(region_cache.glob('*.npz')):
                with np.load(path, allow_pickle=False) as data:
                    for mask, baseline, candidate in zip(data['masks'], data['baseline'], data['candidate']):
                        region_audit.update(mask, baseline, candidate)
    if region_audit is not None:
        results['region_audit'] = region_audit.summary()
    if a.matched_fpr:
        from zero_shot.region_audit import matched_fpr_audit

        results['matched_fpr_audit'] = matched_fpr_audit(sorted(region_cache.glob('*.npz')), a.matched_fpr)
    if a.score_ablation:
        classes = [row['image_score_ablation'] for row in per_class.values()]
        results['image_score_ablation'] = {
            name: {metric: float(np.mean([row[name][metric] for row in classes]))
                   for metric in ('auroc', 'f1', 'ap')}
            for name in classes[0]
        }
    path = Path(a.out) / 'results.json'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(results, f, indent=1)
    temporary.replace(path)
    print(f'saved -> {path}')


if __name__ == '__main__':
    main()
