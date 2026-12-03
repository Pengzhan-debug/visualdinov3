"""Fit a structural map head within one VisA category holdout."""

from __future__ import annotations

from collections import Counter
import random
from types import SimpleNamespace

import torch

from utils.transforms import get_transform
from zero_shot.correction import focal_dice_loss
from zero_shot.dino_extractor import DINOExtractor
from zero_shot.evidence import patch_score, resize_logits
from zero_shot.manifest import ManifestDataset
from zero_shot.structural_map import STRUCTURE_OPERATIONS, StructuralMapHead, structure_edit
from zero_shot.train_evidence import _rank, _training_split


def fit(path, source_root, manifest, holdout, profile, device, settings):
    seed = settings['seed']
    torch.manual_seed(seed)
    train_rng, edit_rng = random.Random(seed), random.Random(seed)
    pairs, calibration = _training_split(manifest, set(holdout), settings['calibration_per_class'], train_rng)
    size = profile['image_size']
    available = profile['layers']
    layers = settings.get('layers', available[-2:])
    if len(layers) != 2 or sorted(set(layers)) != layers or not set(layers).issubset(available):
        raise ValueError(f'Choose two distinct feature layers in ascending order from {available}')
    donor_layer = available[-1]
    feature_layers = sorted({*layers, donor_layer})
    donor_index = feature_layers.index(donor_layer)
    transform, mask_transform = get_transform(SimpleNamespace(image_size=size), mask_nearest=True)
    groups = {cls: tuple(ManifestDataset(str(source_root), rows, transform, mask_transform) for rows in split)
              for cls, split in pairs.items()}
    normal_calibration = ManifestDataset(str(source_root), calibration, transform, mask_transform)
    dino = DINOExtractor(layers=feature_layers, device=device)
    model_config = {'layers': layers}
    model = StructuralMapHead(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    patch_ratio = settings['patch_ratio']
    counts = Counter()
    skipped_edits = 0

    def dense(logits, mask):
        return focal_dice_loss(resize_logits(logits, mask.shape[-2:]), mask)

    def features(image):
        return dino.extract(image.unsqueeze(0))

    for epoch in range(settings['epochs']):
        total = 0.0
        model.train()
        for _ in range(settings['steps_per_epoch']):
            clean_ds, real_ds = groups[train_rng.choice(sorted(groups))]
            clean = clean_ds[train_rng.randrange(len(clean_ds))]['img']
            real = real_ds[train_rng.randrange(len(real_ds))]
            clean_features = features(clean)
            clean_map = model(clean_features, feature_layers)
            clean_score = patch_score(clean_map, patch_ratio)
            real_map = model(features(real['img']), feature_layers)
            real_mask = real['img_mask'].unsqueeze(0).to(device)
            real_loss = dense(clean_map, torch.zeros_like(real_mask))
            if real_mask.any():
                real_loss = 0.5 * (real_loss + dense(real_map, real_mask))
            loss = real_loss + 0.25 * _rank(clean_score, patch_score(real_map, patch_ratio))

            operation = edit_rng.choice(STRUCTURE_OPERATIONS)
            grid = edit_rng.choice(settings['edit_grids'])
            edited, mask = structure_edit(clean, clean_features[donor_index], operation, edit_rng, grid=grid)
            if mask.sum().item() >= settings['min_edit_pixels']:
                edit_map = model(features(edited), feature_layers)
                loss = (loss + 0.5 * dense(edit_map, mask.unsqueeze(0).to(device))
                        + 0.25 * _rank(clean_score, patch_score(edit_map, patch_ratio)))
                counts[operation] += 1
            else:
                skipped_edits += 1

            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite structural map loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f'Structure training epoch {epoch + 1}/{settings["epochs"]}, '
              f'loss={total / settings["steps_per_epoch"]:.4f}', flush=True)

    if not counts:
        raise ValueError('Training produced no effective structural edits')
    model.eval()
    stats = {'image': [], 'pixel': []}
    with torch.no_grad():
        for item in normal_calibration:
            logits = model(features(item['img']), feature_layers)
            stats['image'].append(patch_score(logits, patch_ratio).cpu())
            stats['pixel'].append(resize_logits(logits, (size, size))[0, 0, ::4, ::4].flatten().cpu())
    calibration_stats = {}
    for key, samples in stats.items():
        values = torch.cat(samples)
        if not torch.isfinite(values).all():
            raise RuntimeError(f'Non-finite {key} calibration')
        calibration_stats[key] = {'mean': values.mean().item(), 'std': values.std(unbiased=False).clamp_min(1e-3).item()}
    training = {'training_classes': sorted(groups), 'holdout_classes': holdout,
                'structure_layers': layers, 'edit_donor_layer': donor_layer,
                'calibration_paths': [item['img_path'] for item in calibration],
                'edit_operation_counts': {op: counts[op] for op in STRUCTURE_OPERATIONS},
                'skipped_edits': skipped_edits,
                'calibration': calibration_stats}
    temporary = path.with_suffix('.tmp')
    torch.save({'state_dict': model.cpu().state_dict(), 'profile': profile, 'model': model_config,
                'calibration': calibration_stats, 'patch_ratio': patch_ratio, 'training': training}, temporary)
    temporary.replace(path)
    return training
