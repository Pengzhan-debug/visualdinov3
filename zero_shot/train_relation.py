"""Compare 4x4 and 4x4+8x8 relation heads on VisA source holdout classes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from types import SimpleNamespace

import torch

from utils.transforms import get_transform
from zero_shot.dino_extractor import DINOExtractor
from zero_shot.evidence import PatchRelationHead, pool_relation_regions
from zero_shot.manifest import ManifestDataset, load_manifest
from zero_shot.metrics import sample_metrics
from zero_shot.pixel_sweep import _digest
from zero_shot.train_evidence import _rank, _training_split


def perturb_grid(feature, rng):
    """Swap or duplicate the same coarse region before either head pools it."""
    h, w = feature.shape[-2:]
    if h % 4 or w % 4:
        raise ValueError('Relation training needs a feature grid divisible by four')
    h, w = h // 4, w // 4
    first, second = rng.sample(range(16), 2)
    fy, fx = divmod(first, 4)
    sy, sx = divmod(second, 4)
    first = (..., slice(fy * h, (fy + 1) * h), slice(fx * w, (fx + 1) * w))
    second = (..., slice(sy * h, (sy + 1) * h), slice(sx * w, (sx + 1) * w))
    changed = feature.clone()
    changed[first] = feature[second]
    if rng.random() < 0.5:
        changed[second] = feature[first]
    return changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence_ckpt', required=True, help='Deployed evidence.pth to supply the frozen pixel branch')
    p.add_argument('--source_root', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--holdout_classes', nargs='+', required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--pairs_per_epoch', type=int, default=400)
    p.add_argument('--calibration_per_class', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if min(a.epochs, a.pairs_per_epoch, a.calibration_per_class) < 1:
        p.error('Epochs, pairs per epoch and calibration counts must be positive')
    a.evidence_ckpt = str(Path(a.evidence_ckpt).resolve())
    a.manifest = str(Path(a.manifest).resolve())
    a.source_root = str(Path(a.source_root).resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / 'selection.json'
    if path.exists():
        p.error(f'Source selection already exists at {path}. Use a new output directory for another run.')

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    manifest = load_manifest(a.manifest)
    holdout = sorted(set(a.holdout_classes))
    pairs, calibration = _training_split(manifest, holdout, a.calibration_per_class, rng)
    validation = {cls: [e for e in manifest['val'] if e['cls_name'] == cls] for cls in holdout}
    for cls, rows in validation.items():
        if {int(e['anomaly']) for e in rows} != {0, 1}:
            p.error(f'Held-out class {cls} needs both labels in source validation')

    base = torch.load(a.evidence_ckpt, map_location='cpu')
    model_config = dict(base['model'])
    if tuple(model_config.get('relation_grids', (4,))) != (4,):
        p.error('Expected the deployed 4x4 evidence checkpoint')
    profile = base['profile']
    transform, _ = get_transform(SimpleNamespace(image_size=profile['image_size']), mask_nearest=True)
    dino = DINOExtractor(layers=(profile['layers'][-1],), device=a.device)

    def dataset(entries):
        return ManifestDataset(a.source_root, entries, transform, None)

    def features(item):
        return dino.extract(item['img'].unsqueeze(0))[-1]

    configs = {'4x4': {**model_config, 'relation_grids': (4,)},
               '4x4_8x8': {**model_config, 'relation_grids': (4, 8)}}
    models = {name: PatchRelationHead(**config) for name, config in configs.items()}
    control, multiscale = models.values()
    control.local_heads.load_state_dict({key.removeprefix('local_heads.'): value
                                         for key, value in base['state_dict'].items()
                                         if key.startswith('local_heads.')})
    shared = control.state_dict()
    positions = multiscale.positions.detach().clone()
    positions[:, :shared['positions'].shape[1]] = shared['positions']
    multiscale.load_state_dict({**shared, 'positions': positions})
    optimizers = {}
    for name, model in models.items():
        model.to(a.device)
        model.local_heads.requires_grad_(False)
        optimizers[name] = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-4)

    def score(model, feature):
        return model.relation_score(pool_relation_regions(feature, model.relation_grids))

    training = {cls: tuple(dataset(group) for group in groups) for cls, groups in pairs.items()}
    classes = list(training)
    for epoch in range(a.epochs):
        totals = dict.fromkeys(models, 0.0)
        for _ in range(a.pairs_per_epoch):
            groups = training[rng.choice(classes)]
            normal, anomaly = (features(ds[rng.randrange(len(ds))]) for ds in groups)
            changed = perturb_grid(normal, rng)
            for name, model in models.items():
                normal_logit = score(model, normal)
                loss = 0.5 * (_rank(normal_logit, score(model, anomaly)) + _rank(normal_logit, score(model, changed)))
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite relation loss for {name}')
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                totals[name] += loss.item()
        print(f'Epoch {epoch + 1}/{a.epochs}', {name: total / a.pairs_per_epoch for name, total in totals.items()}, flush=True)

    for model in models.values():
        model.eval()
    stats = {name: [] for name in models}
    per_class = {name: {} for name in models}
    with torch.no_grad():
        for item in dataset(calibration):
            feature = features(item)
            for name, model in models.items():
                stats[name].append(score(model, feature).cpu())
        for cls, entries in validation.items():
            predictions = {name: [] for name in models}
            labels = []
            for item in dataset(entries):
                feature = features(item)
                labels.append(item['anomaly'])
                for name, model in models.items():
                    predictions[name].append(score(model, feature).item())
            for name in models:
                per_class[name][cls] = {'n': len(labels), **sample_metrics(labels, predictions[name])}

    candidates = {}
    config = {**vars(a), 'out': str(a.out)}
    for name, model in models.items():
        values = torch.cat(stats[name])
        relation_stats = {'mean': values.mean().item(), 'std': values.std(unbiased=False).clamp_min(1e-3).item()}
        filename = f'{name}.pth'
        checkpoint = a.out / filename
        temp = checkpoint.with_suffix('.tmp')
        torch.save({**base, 'model': configs[name], 'state_dict': model.cpu().state_dict(),
                    'calibration': {**base['calibration'], 'relation': relation_stats},
                    'relation_training': config}, temp)
        temp.replace(checkpoint)
        mean = {key: sum(row[key] for row in per_class[name].values()) / len(holdout)
                for key in ('auroc', 'ap', 'f1')}
        candidates[name] = {'checkpoint': filename, 'sha256': _digest(checkpoint),
                            'mean': mean, 'per_class': per_class[name]}

    before, after = (candidates[name]['mean'] for name in models)
    improved = after['auroc'] > before['auroc'] and after['ap'] >= before['ap']
    selection = {'selected': '4x4_8x8' if improved else 'deployed', 'candidates': candidates,
                 'config': config, 'training_classes': classes, 'holdout_classes': holdout,
                 'relation_calibration_count': len(calibration),
                 'evidence_sha256': _digest(Path(a.evidence_ckpt)),
                 'source_manifest_sha256': _digest(Path(a.manifest))}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(selection, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    print(f"Source selected {selection['selected']} -> {path}")


if __name__ == '__main__':
    main()
