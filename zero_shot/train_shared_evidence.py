"""Joint source-domain training of the two outputs of the shared evidence head."""

from collections import Counter
import random

import torch
import torch.nn.functional as F

from VisualAD_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from zero_shot.correction import focal_dice_loss
from zero_shot.evidence import patch_score, resize_logits, standardize
from zero_shot.saf_boundary import _paired_datasets, _sample_pairs
from zero_shot.structural_map import STRUCTURE_OPERATIONS, structure_edit
from zero_shot.train_saf_full_model import image_rank_loss, small_region_loss


def _photometric_view(image, span, rng):
    shape = (3, 1, 1)
    mean = image.new_tensor(OPENAI_DATASET_MEAN).view(shape)
    std = image.new_tensor(OPENAI_DATASET_STD).view(shape)
    rgb = (image * std + mean).clamp(0, 1)
    center = rgb.mean(dim=(-2, -1), keepdim=True)
    contrast, brightness = (rng.uniform(1 - span, 1 + span) for _ in range(2))
    changed = ((center + contrast * (rgb - center)) * brightness).clamp(0, 1)
    return (changed - mean) / std


def _background_term(prediction, teacher, mask, stats):
    mask = mask[None, None].to(device=prediction.device, dtype=torch.float32)
    background = F.adaptive_avg_pool2d(mask, prediction.shape[-2:]) == 0
    error = F.smooth_l1_loss(standardize(prediction, stats), standardize(teacher, stats), reduction='none')
    return (error * background).sum() / background.sum().clamp_min(1)


def _background_loss(model, images, masks, fixed, span, rng):
    scales = (model.calibration['pixel'], model.structure_stats['pixel'])
    losses = []
    for image, mask, context in zip(images, masks, fixed):
        _, features, _ = model._dino_inputs(_photometric_view(image, span, rng).unsqueeze(0))
        logits = model.head(features)
        for prediction, teacher, stats in zip(logits, context.original, scales):
            losses.append(_background_term(prediction, teacher, mask, stats))
    return torch.stack(losses).mean()


def _initial_difference(outputs, fixed):
    differences = {'local': 0., 'structure': 0.}
    for maps, context in zip(outputs, fixed):
        for key, value, original in zip(differences, maps, context.original):
            torch.testing.assert_close(value, original, rtol=2e-3, atol=5e-4)
            differences[key] = max(differences[key], float((value - original).detach().abs().max()))
    return differences


def fit(model, root, groups, settings):
    """Use only VisA training images and the calibration already stored by A."""
    seed = settings['seed']
    torch.manual_seed(seed)
    sample_rng, edit_rng, view_rng = (random.Random(seed + offset) for offset in range(3))
    datasets = _paired_datasets(model.scorer, root, groups)
    classes = sorted(datasets)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=settings['learning_rate'], weight_decay=0.01)
    device = model.scorer.device
    z0_stats = model.calibration['z0']
    ratio = model.config['patch_ratio']
    history = []
    model.head.train()
    for epoch in range(settings['epochs']):
        totals = dict.fromkeys(('local_mask', 'structure_mask', 'structure_edit', 'image_rank', 'image_anchor',
                               'small_region', 'background_consistency'), 0.)
        edits = Counter()
        skipped = 0
        for step in range(settings['steps_per_epoch']):
            items = _sample_pairs(datasets, classes, sample_rng, settings['pairs_per_step'])
            images = [item['img'] for item in items]
            masks = torch.stack([item['img_mask'][0] for item in items]) > 0.5
            mask_batch = masks[:, None].to(device=device, dtype=torch.float32)
            fixed = [model.fixed_evidence(image.unsqueeze(0)) for image in images]
            optimizer.zero_grad(set_to_none=True)
            logits = [model.head(context.features) for context in fixed]
            if epoch == 0 and step == 0:
                initial = _initial_difference(logits, fixed)
            local, structure = (torch.cat(branch) for branch in zip(*logits))
            size = masks.shape[-2:]
            local_mask = focal_dice_loss(resize_logits(local, size), mask_batch)
            structure_mask = focal_dice_loss(resize_logits(structure, size), mask_batch)

            scores = torch.stack([model.image_score(value.double(), context, z0_stats)
                                  for value, context in zip(patch_score(local, ratio), fixed)])
            teacher = scores.new_tensor([model.image_score(float(patch_score(context.original[0], ratio)[0]),
                                                           context, z0_stats) for context in fixed])
            rank, anchor = image_rank_loss(scores, teacher, margin=settings['image_margin'],
                                           keep_fraction=settings['keep_teacher_gap'])
            maps = torch.stack([model.pixel_map(output, context) for output, context in zip(logits, fixed)])
            region = small_region_loss(maps, masks, margin=settings['region_margin'],
                                       background_fraction=settings['background_fraction']).to(device)

            operation = edit_rng.choice(STRUCTURE_OPERATIONS)
            changed, edit_mask = structure_edit(images[0], fixed[0].donor, operation, edit_rng,
                                                grid=edit_rng.choice(settings['edit_grids']))
            edit = local_mask.new_zeros(())
            if edit_mask.sum().item() >= settings['min_edit_pixels']:
                _, edit_features, _ = model._dino_inputs(changed.unsqueeze(0))
                _, edited_structure = model.head(edit_features)
                edit = focal_dice_loss(resize_logits(edited_structure, size), edit_mask[None].to(mask_batch))
                edits[operation] += 1
            else:
                skipped += 1

            consistency = _background_loss(model, images, masks, fixed, settings['photometric_span'], view_rng)
            loss = (0.5 * (local_mask + structure_mask) + settings['edit_weight'] * edit
                    + rank.to(local_mask) + settings['anchor_weight'] * anchor.to(local_mask)
                    + settings['region_weight'] * region + settings['background_weight'] * consistency)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite shared evidence loss')
            loss.backward()
            optimizer.step()
            for name, value in zip(totals, (local_mask, structure_mask, edit, rank, anchor, region, consistency)):
                totals[name] += value.item()
        losses = {name: value / settings['steps_per_epoch'] for name, value in totals.items()}
        history.append({'losses': losses, 'structure_edits': dict(edits), 'skipped_structure_edits': skipped})
        print(f'Shared head epoch {epoch + 1}/{settings["epochs"]}: {losses}', flush=True)
    if not any(row['structure_edits'] for row in history):
        raise RuntimeError('Training did not produce any effective structural edits')
    model.head.eval()
    return {'initial_max_abs_logit_error': initial, 'epochs': history}
