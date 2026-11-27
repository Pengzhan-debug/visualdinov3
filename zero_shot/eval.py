"""Single-image evaluation for the bank-free six-group study.

Every image is scored independently: no memory, no test-stream bank, no
cross-image aggregation.  The image-level score is always the top-1% of Z0 (the
plan keeps it fixed so the six groups differ only in the pixel map).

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
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from utils.transforms import get_transform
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
    p.add_argument('--variant', default='a0', choices=['a0', 'a1', 'a2', 'b0', 'b1', 'b2'])
    p.add_argument('--z0_mode', default='sum', choices=['sum', 'consistency'])
    p.add_argument('--topk_ratio', type=float, default=0.01)
    p.add_argument('--classes', nargs='*', default=None)
    p.add_argument('--limit_per_class', type=int, default=0)
    p.add_argument('--alpha', type=float, default=0.3)
    p.add_argument('--topk', type=int, default=8)
    p.add_argument('--window', type=int, default=5)
    p.add_argument('--dino_layer', type=int, default=-1)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--shuffle_check', action='store_true')
    p.add_argument('--out', required=True)
    return p.parse_args()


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

    manifest_path = a.manifest
    if manifest_path is None:
        manifest_path = os.path.join(a.out, 'target_manifest.json')
        build_target_manifest(a.target_root, manifest_path)
    manifest = load_manifest(manifest_path)
    root = manifest.get('root', a.target_root)

    scorer = CLIPScorer(a.checkpoint, device=a.device)
    size = scorer.image_size
    preprocess, target_transform = get_transform(SimpleNamespace(image_size=size), mask_nearest=True)
    groups = _grouped(manifest['eval'], a.classes, a.limit_per_class)

    need_dino = a.variant != 'a0'
    dino = None
    if need_dino:
        from zero_shot.dino_extractor import DINOExtractor
        from zero_shot.graph import build_edges, propagate_map, propagate
        from zero_shot.gate import edge_features
        dino = DINOExtractor(layers=scorer.features_list, device=a.device)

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

    per_class = {}
    for cls, cls_entries in groups.items():
        ds = ManifestDataset(root, cls_entries, preprocess, target_transform)
        maps, masks, scores, labels, paths = [], [], [], [], []
        order = list(range(len(ds)))
        if a.shuffle_check:
            import random
            random.Random(0).shuffle(order)
        for i in order:
            item = ds[i]
            image = item['img'].unsqueeze(0)
            out = scorer.predict(image, z0_mode=a.z0_mode, topk_ratio=a.topk_ratio)
            score, z = out['score'], out['map']
            feats = dino.extract(image) if need_dino else None

            with torch.no_grad():
                if a.variant.startswith('b'):
                    delta = head(out['grids'], feats, head.dino_layers, size)[0, 0].cpu()
                    z = z + delta
                if a.variant in ('a1', 'b1'):
                    li = a.dino_layer if a.dino_layer >= 0 else len(feats) + a.dino_layer
                    idx, aff, grid = build_edges(feats[li], k=a.topk, window=a.window)
                    z = propagate_map(z, idx, aff, grid, alpha=a.alpha)
                elif a.variant in ('a2', 'b2'):
                    z = gated_map(z, feats)

            maps.append(z.numpy())
            mask = item['img_mask']
            mask = mask.squeeze().numpy() if torch.is_tensor(mask) else np.zeros((size, size))
            masks.append(mask > 0.5)
            scores.append(score)
            labels.append(int(item['anomaly']))
            paths.append(item['img_path'])

        pm = pixel_metrics(np.stack(masks), np.stack(maps))
        sm = sample_metrics(labels, scores)
        diag = sorted(zip(paths, scores, [float(np.asarray(m).sum()) for m in maps], labels))
        per_class[cls] = {
            **pm, **{'sample_' + k: v for k, v in sm.items()}, 'n': len(labels),
            'diag': [{'path': p, 'score': s, 'map_sum': ms, 'label': lb}
                     for p, s, ms, lb in diag],
        }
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

    with open(os.path.join(a.out, 'results.json'), 'w') as f:
        json.dump({'config': vars(a), 'mean': mean, 'per_class': per_class}, f, indent=1)
    print(f"saved -> {a.out}/results.json")


if __name__ == '__main__':
    main()
