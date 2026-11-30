"""Fit patch and relation heads from source masks and within-class image pairs."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from utils.transforms import get_transform
from zero_shot.correction import focal_dice_loss
from zero_shot.dino_extractor import DINOExtractor
from zero_shot.evidence import (
    PatchRelationHead, evidence_profile, patch_score, perturb_regions, prepare_features, resize_logits,
)
from zero_shot.image_scoring import add_scoring_args, validate_scoring_args
from zero_shot.manifest import ManifestDataset, load_manifest
from zero_shot.scorer import CLIPScorer


def _training_split(manifest, holdout, calibration_per_class, rng):
    if manifest.get('source') is not True or not manifest.get('train') or not manifest.get('val'):
        raise ValueError('Expected a source manifest with train and val entries')
    validation = {entry['img_path'] for entry in manifest['val']}
    if validation.intersection(entry['img_path'] for entry in manifest['train']):
        raise ValueError('Source train and val paths overlap')
    by_class = {}
    for entry in manifest['train']:
        cls = entry['cls_name']
        if cls not in holdout:
            by_class.setdefault(cls, ([], []))[int(entry['anomaly'])].append(entry)

    calibration = []
    pairs = {}
    for cls, (normal, positive) in by_class.items():
        if not normal or not positive:
            continue
        rng.shuffle(normal)
        split = min(calibration_per_class, len(normal) - 1)
        calibration.extend(normal[:split])
        pairs[cls] = (normal[split:], positive)
    if not pairs or not calibration:
        raise ValueError('Need within-class normal/anomalous pairs and held-out source normals')
    return pairs, calibration


def _pixel_loss(logits, item, clip_map, threshold, hard_weight):
    if not torch.is_tensor(item['img_mask']):
        if item['anomaly']:
            return None
        mask = torch.zeros_like(clip_map, device=logits.device)[None, None]
    else:
        mask = (item['img_mask'].to(logits.device).reshape(1, 1, *clip_map.shape) > 0.5).float()
    if item['anomaly'] and not mask.any():
        return None
    clip_map = clip_map.to(logits.device)[None, None]
    hard = ((mask > 0) & (clip_map < threshold)) | ((mask == 0) & (clip_map > threshold))
    weight = torch.ones_like(mask).masked_fill(hard, hard_weight)
    return focal_dice_loss(resize_logits(logits, mask.shape[-2:]), mask, weight)


def _rank(normal, anomaly):
    return F.softplus(normal - anomaly + 0.5).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--source_root', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--patch_input', choices=('dino', 'clip'), default='dino')
    p.add_argument('--patch_layers', nargs='+', type=int, default=[12, 18])
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--patch_ratio', type=float, default=0.01)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--pairs_per_epoch', type=int, default=400)
    p.add_argument('--calibration_per_class', type=int, default=8)
    p.add_argument('--hard_weight', type=float, default=3.0)
    p.add_argument('--holdout_classes', nargs='*', default=[])
    p.add_argument('--seed', type=int, default=42)
    add_scoring_args(p)
    a = p.parse_args()
    validate_scoring_args(p, a)
    if a.hidden < 4 or a.hidden % 4 or min(a.epochs, a.pairs_per_epoch, a.calibration_per_class) < 1:
        p.error('hidden must be a positive multiple of 4; epochs, pairs and calibration must be positive')
    if not 0 < a.patch_ratio <= 1 or not 1 <= a.hard_weight < float('inf'):
        p.error('patch_ratio must be in (0, 1] and hard_weight must be finite and at least 1')
    if len(a.patch_layers) != len(set(a.patch_layers)):
        p.error('patch_layers must be distinct')

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    pairs, calibration = _training_split(load_manifest(a.manifest), set(a.holdout_classes),
                                         a.calibration_per_class, rng)
    scorer = CLIPScorer(a.checkpoint, device=a.device, restore_ln_post=not a.legacy_ln_post)
    if not set(a.patch_layers).issubset(scorer.features_list):
        p.error('patch_layers must be among the base checkpoint feature layers')
    dino = DINOExtractor(layers=scorer.features_list, device=a.device)
    transform, mask_transform = get_transform(SimpleNamespace(image_size=scorer.image_size), mask_nearest=True)
    calib_ds = ManifestDataset(a.source_root, calibration, transform, mask_transform)
    training = {cls: tuple(ManifestDataset(a.source_root, group, transform, mask_transform)
                           for group in groups) for cls, groups in pairs.items()}
    classes = list(training)

    def clip_predict(item):
        return scorer.predict(item['img'].unsqueeze(0), z0_mode=a.z0_mode, topk_ratio=a.topk_ratio)

    def features(item, clip_out):
        dino_features = dino.extract(item['img'].unsqueeze(0))
        return prepare_features(clip_out, dino_features, scorer.features_list, a.patch_layers, a.patch_input)

    normal_maps = [clip_predict(item)['map'][::4, ::4].reshape(-1) for item in calib_ds]
    threshold = float(torch.quantile(torch.cat(normal_maps), 0.99))
    patch_dim = 1024 if a.patch_input == 'dino' else scorer.feature_dim
    model_config = {'patch_dim': patch_dim, 'layer_count': len(a.patch_layers), 'hidden': a.hidden}
    model = PatchRelationHead(**model_config).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for epoch in range(a.epochs):
        total = 0.0
        model.train()
        for _ in range(a.pairs_per_epoch):
            datasets = training[rng.choice(classes)]
            items = [ds[rng.randrange(len(ds))] for ds in datasets]
            clips = [clip_predict(item) for item in items]
            inputs = [features(item, out) for item, out in zip(items, clips)]
            local = [model.patch_map(f) for f, _ in inputs]
            relations = [model.relation_score(regions) for _, regions in inputs]
            changed_relation = model.relation_score(perturb_regions(inputs[0][1], rng))
            dense = [_pixel_loss(logits, item, out['map'], threshold, a.hard_weight)
                     for logits, item, out in zip(local, items, clips)]
            dense = torch.stack([d for d in dense if d is not None]).mean()
            loss = (dense + 0.5 * _rank(*[patch_score(patch, a.patch_ratio) for patch in local])
                    + 0.5 * _rank(*relations) + 0.5 * _rank(relations[0], changed_relation))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite source training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        print(f'Epoch {epoch + 1}/{a.epochs} source training loss {total / a.pairs_per_epoch:.4f}', flush=True)

    samples = {key: [] for key in ('z0', 'patch', 'pixel', 'relation')}
    model.eval()
    with torch.no_grad():
        for item in calib_ds:
            clip_out = clip_predict(item)
            f, regions = features(item, clip_out)
            logits = model.patch_map(f)
            samples['z0'].append(torch.tensor([clip_out['score']]))
            samples['patch'].append(patch_score(logits, a.patch_ratio).cpu())
            samples['pixel'].append(logits.flatten().cpu())
            samples['relation'].append(model.relation_score(regions).cpu())
    stats = {}
    for key, chunks in samples.items():
        vals = torch.cat(chunks)
        stats[key] = {'mean': float(vals.mean()), 'std': float(vals.std(unbiased=False).clamp_min(1e-3))}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'evidence.pth'
    temp = path.with_suffix('.tmp')
    torch.save({'state_dict': model.state_dict(), 'model': model_config, 'calibration': stats,
                'profile': evidence_profile(a, scorer), 'config': vars(a),
                'source_classes': classes, 'calibration_count': len(calib_ds),
                'source_hard_threshold': threshold}, temp)
    temp.replace(path)
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
