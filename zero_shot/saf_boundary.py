"""Paired SAF training with the frozen VisualAD backbone and fixed inference."""

from __future__ import annotations

from copy import deepcopy
import random
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from utils.loss import BinaryDiceLoss, FocalLoss
from utils.scoring import reduce_anomaly_map
from utils.training_utils import compute_segmentation_loss
from utils.transforms import get_transform
from zero_shot.manifest import ManifestDataset
from zero_shot.metrics import pixel_metrics, sample_metrics, summarize
from zero_shot.region_audit import matched_fpr_audit
from zero_shot.scorer import CLIPScorer


def directional_boundary_loss(probability, mask, radius=7):
    """Match signed horizontal and vertical mask gradients in a boundary band."""
    hard = mask[:, None].float()
    target = F.avg_pool2d(hard, 5, stride=1, padding=2, count_include_pad=False)
    size = 2 * radius + 1

    def dilate(value):
        value = F.max_pool2d(value, (1, size), stride=1, padding=(0, radius))
        return F.max_pool2d(value, (size, 1), stride=1, padding=(radius, 0))

    band = (dilate(hard) + dilate(-hard)) > 0
    pred = probability[:, None]
    dx = target[..., 1:] - target[..., :-1]
    dy = target[..., 1:, :] - target[..., :-1, :]
    px = pred[..., 1:] - pred[..., :-1]
    py = pred[..., 1:, :] - pred[..., :-1, :]
    horizontal = band[..., 1:] | band[..., :-1]
    vertical = band[..., 1:, :] | band[..., :-1, :]
    error = ((px - dx).abs() * horizontal).sum() + ((py - dy).abs() * vertical).sum()
    target_mass = (dx.abs() * horizontal).sum() + (dy.abs() * vertical).sum()
    return error / target_mass.clamp_min(1.0)


def _z0(maps):
    return torch.stack([image_map.float() for image_map in maps], dim=0).sum(0)


def _dataset(scorer, root, entries):
    args = SimpleNamespace(image_size=scorer.image_size)
    preprocess, mask_transform = get_transform(args, mask_nearest=True)
    return ManifestDataset(str(root), entries, preprocess, mask_transform)


def _load(checkpoint, device):
    scorer = CLIPScorer(str(checkpoint), device=device)
    if not scorer.layer_transforms or not scorer.restored_ln_post:
        raise ValueError('Expected the trained VisualAD checkpoint with SAF and trained LayerNorm')
    scorer.model.requires_grad_(False)
    if scorer.cross_attn is not None:
        scorer.cross_attn.requires_grad_(False)
    if scorer.spatial_refiner is not None:
        scorer.spatial_refiner.requires_grad_(False)
    return scorer


def _paired_datasets(scorer, root, groups):
    return {
        cls: [_dataset(scorer, root, [entry for entry in entries if int(entry['anomaly']) == label])
              for label in (0, 1)]
        for cls, entries in groups.items()
    }


def _sample_pairs(datasets, classes, rng, count):
    items = []
    for _ in range(count):
        items.extend(ds[rng.randrange(len(ds))] for ds in datasets[rng.choice(classes)])
    return items


def _save_saf(checkpoint, arms, outputs, feature_layers):
    base = torch.load(checkpoint, map_location='cpu')
    for key in ('optimizer_state_dict', 'scheduler_state_dict'):
        base.pop(key, None)
    for name, transforms in arms.items():
        transforms.cpu()
        if '_shared_adapter' in base['layer_transforms']:
            first = transforms[f'layer_{feature_layers[0]}']
            saf_state = {'_shared_adapter': first.adapter.state_dict()}
        else:
            saf_state = {key: transform.state_dict() for key, transform in transforms.items()}
        path = outputs[name]
        temp = path.with_suffix('.tmp')
        torch.save({**base, 'layer_transforms': saf_state}, temp)
        temp.replace(path)


def fit(checkpoint, root, groups, outputs, settings, device, *, objective='directional'):
    """Update only SAF. One shared frozen forward supplies both training arms."""
    seed = settings['seed']
    torch.manual_seed(seed)
    rng = random.Random(seed)
    scorer = _load(checkpoint, device)
    use_margin = objective == 'prototype_margin'
    auxiliary_name = 'margin' if use_margin else 'boundary'
    if use_margin:
        from zero_shot.saf_prototype_margin import prototype_margin_loss

    arms = {name: deepcopy(scorer.layer_transforms).train() for name in outputs}
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=0.01)
                  for name, model in arms.items()}
    datasets = _paired_datasets(scorer, root, groups)
    classes = sorted(datasets)
    focal, dice = FocalLoss(), BinaryDiceLoss()
    history = []
    for epoch in range(settings['epochs']):
        totals = {name: {'segmentation': 0.0, 'image': 0.0, auxiliary_name: 0.0} for name in arms}
        for _ in range(settings['steps_per_epoch']):
            items = _sample_pairs(datasets, classes, rng, settings['pairs_per_step'])
            images = torch.stack([item['img'] for item in items])
            masks = (torch.stack([item['img_mask'][0] for item in items]).to(device) > 0.5).float()
            labels = torch.tensor([item['anomaly'] for item in items], dtype=torch.float32, device=device)
            encoded = scorer.encode_layers(images)
            if use_margin:
                with torch.no_grad():
                    frozen_margins = [margin for _, margin, _ in
                                      scorer.layer_patch_margins(encoded, scorer.layer_transforms)]
            for name, model in arms.items():
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                patch_margins = [margin for _, margin, _ in scorer.layer_patch_margins(encoded, model)]
                maps = [scorer.map_from_patch_margin(margin).float() for margin in patch_margins]
                z0 = _z0(maps)
                probabilities = [amap.sigmoid() for amap in maps]
                segmentation = compute_segmentation_loss(
                    [torch.stack((1 - p, p), dim=1) for p in probabilities], masks, focal, dice)
                image_loss = F.binary_cross_entropy_with_logits(reduce_anomaly_map(z0), labels)
                auxiliary = z0.new_zeros(())
                if name == 'prototype_margin':
                    auxiliary = torch.stack([
                        prototype_margin_loss(pred, ref, masks, margin=settings['prototype_margin'],
                                              hard_patches=settings['hard_patches'],
                                              minimum_patch_coverage=settings['minimum_patch_coverage'])
                        for pred, ref in zip(patch_margins, frozen_margins)
                    ]).mean()
                elif name == 'directional':
                    auxiliary = directional_boundary_loss(z0.sigmoid(), masks, radius=settings['boundary_radius'])
                loss = segmentation + image_loss + settings[f'{auxiliary_name}_weight'] * auxiliary
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite SAF training loss for {name}')
                loss.backward()
                optimizer.step()
                totals[name]['segmentation'] += segmentation.item()
                totals[name]['image'] += image_loss.item()
                totals[name][auxiliary_name] += auxiliary.item()
        row = {name: {key: value / settings['steps_per_epoch'] for key, value in losses.items()}
               for name, losses in totals.items()}
        history.append(row)
        print(f'SAF epoch {epoch + 1}/{settings["epochs"]} {row}', flush=True)

    _save_saf(checkpoint, arms, outputs, scorer.features_list)
    return history


@torch.no_grad()
def evaluate(checkpoint, outputs, root, groups, out, device, *, objective='directional'):
    scorer = _load(checkpoint, device)
    arms = {'frozen': scorer.layer_transforms}
    for name, path in outputs.items():
        arms[name] = scorer._load_layer_transforms(torch.load(path, map_location='cpu'))
    per_class = {}
    with TemporaryDirectory(prefix='maps-', dir=out) as tmp:
        cache = []
        for cls, entries in sorted(groups.items()):
            ds = _dataset(scorer, root, entries)
            size = scorer.image_size
            shape = (len(ds), size, size)
            masks = np.empty(shape, dtype=bool)
            maps = {name: np.empty(shape, dtype=np.float32) for name in arms}
            diag = []
            for i, item in enumerate(ds):
                encoded = scorer.encode_layers(item['img'].unsqueeze(0))
                masks[i] = item['img_mask'][0].numpy() > 0.5
                scores = {}
                for name, transforms in arms.items():
                    layers = [amap[0].cpu() for _, amap, _ in scorer.layer_predictions(encoded, transforms)]
                    z0 = scorer.z0(layers)
                    maps[name][i] = z0.numpy()
                    scores[name] = reduce_anomaly_map(z0).item()
                diag.append({'path': entries[i]['img_path'], 'label': item['anomaly'], 'scores': scores})
            labels = [row['label'] for row in diag]
            metrics = {}
            for name, values in maps.items():
                pixel = pixel_metrics(masks, values, pro_mode='visualad')
                image = sample_metrics(labels, [row['scores'][name] for row in diag])
                metrics[name] = {**{f'px_{key}': value for key, value in pixel.items()},
                                 **{f'smp_{key}': value for key, value in image.items()}}
            per_class[cls] = {'metrics': metrics, 'diag': diag}
            path = Path(tmp) / f'{len(cache)}.npz'
            np.savez(path, masks=masks, reference=maps['control'], candidate=maps[objective])
            cache.append(path)
            print(f'SAF evaluation {cls} ({len(ds)} images)', flush=True)
        audit = matched_fpr_audit(cache, [0.01, 0.04])
    means = {name: summarize([row['metrics'][name] for row in per_class.values()]) for name in arms}
    return {'means': means, 'per_class': per_class, f'{objective}_vs_control_matched_fpr': audit,
            'image_size': scorer.image_size, 'image_score': 'z0_topk', 'pro_mode': 'visualad'}
