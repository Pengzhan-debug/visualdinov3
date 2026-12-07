"""Train the two independent layer additions while keeping F frozen."""

from collections import Counter
import random

import torch

from zero_shot.correction import focal_dice_loss
from zero_shot.evidence import patch_score, resize_logits
from zero_shot.saf_boundary import _paired_datasets, _sample_pairs
from zero_shot.shared_layer_evidence import LOCAL_6, STRUCTURE_24
from zero_shot.structural_map import STRUCTURE_OPERATIONS, structure_edit
from zero_shot.train_saf_full_model import image_rank_loss, small_region_loss
from zero_shot.train_shared_evidence import _background_term, _initial_difference, _photometric_view


def _background_losses(model, images, masks, fixed, settings, rng):
    local, structure = [], []
    for image, mask, context in zip(images, masks, fixed):
        view = _photometric_view(image, settings['photometric_span'], rng)
        features = model.layer_features(view.unsqueeze(0))
        local.append(_background_term(model.local_6(features), context.original[0], mask, model.calibration['pixel']))
        structure.append(_background_term(model.structure_24(features), context.original[1], mask,
                                          model.structure_stats['pixel']))
    return torch.stack(local).mean(), torch.stack(structure).mean()


def _region_loss(model, logits, fixed, masks, settings):
    maps = torch.stack([model.pixel_map(output, context) for output, context in zip(logits, fixed)])
    return small_region_loss(maps, masks, margin=settings['region_margin'],
                             background_fraction=settings['background_fraction']).to(model.scorer.device)


def fit(model, root, groups, settings):
    seed = settings['seed']
    torch.manual_seed(seed)
    sample_rng, edit_rng, view_rng = (random.Random(seed + offset) for offset in range(3))
    datasets = _paired_datasets(model.scorer, root, groups)
    classes = sorted(datasets)
    optimizer = torch.optim.AdamW(model.additions.parameters(), lr=settings['learning_rate'], weight_decay=0.01)
    ratio = model.config['patch_ratio']
    z0_stats = model.calibration['z0']
    history = []
    model.additions.train()
    for epoch in range(settings['epochs']):
        totals = {LOCAL_6: dict.fromkeys(('local_mask', 'image_rank', 'image_anchor', 'small_region', 'background'), 0.),
                  STRUCTURE_24: dict.fromkeys(('structure_mask', 'structure_edit', 'small_region', 'background'), 0.)}
        edits = Counter()
        skipped = 0
        for step in range(settings['steps_per_epoch']):
            items = _sample_pairs(datasets, classes, sample_rng, settings['pairs_per_step'])
            images = [item['img'] for item in items]
            masks = torch.stack([item['img_mask'][0] for item in items]) > 0.5
            mask_batch = masks[:, None].to(device=model.scorer.device, dtype=torch.float32)
            fixed, views = zip(*(model.fixed_layers(image.unsqueeze(0)) for image in images))
            optimizer.zero_grad(set_to_none=True)
            local = [model.local_6(view) for view in views]
            structural = [model.structure_24(view) for view in views]
            if epoch == 0 and step == 0:
                initial = _initial_difference(zip(local, structural), fixed)
            size = masks.shape[-2:]
            local_mask = focal_dice_loss(resize_logits(torch.cat(local), size), mask_batch)
            structure_mask = focal_dice_loss(resize_logits(torch.cat(structural), size), mask_batch)

            scores = torch.stack([model.image_score(patch_score(prediction, ratio)[0].double(), context, z0_stats)
                                  for prediction, context in zip(local, fixed)])
            teacher = scores.new_tensor([model.image_score(float(patch_score(context.original[0], ratio)[0]),
                                                           context, z0_stats) for context in fixed])
            rank, anchor = image_rank_loss(scores, teacher, margin=settings['image_margin'],
                                           keep_fraction=settings['keep_teacher_gap'])
            local_region = _region_loss(model, [(x, t.original[1]) for x, t in zip(local, fixed)], fixed, masks, settings)
            structure_region = _region_loss(model, [(t.original[0], x) for x, t in zip(structural, fixed)],
                                            fixed, masks, settings)

            operation = edit_rng.choice(STRUCTURE_OPERATIONS)
            changed, edit_mask = structure_edit(images[0], fixed[0].donor, operation, edit_rng,
                                                grid=edit_rng.choice(settings['edit_grids']))
            edit = structure_mask.new_zeros(())
            if edit_mask.sum().item() >= settings['min_edit_pixels']:
                edited_structure = model.structure_24(model.layer_features(changed.unsqueeze(0)))
                edit = focal_dice_loss(resize_logits(edited_structure, size), edit_mask[None].to(mask_batch))
                edits[operation] += 1
            else:
                skipped += 1

            local_background, structure_background = _background_losses(model, images, masks, fixed, settings, view_rng)
            loss_6 = (0.5 * local_mask + rank.to(local_mask) + settings['anchor_weight'] * anchor.to(local_mask)
                      + settings['region_weight'] * local_region + settings['background_weight'] * local_background)
            loss_24 = (0.5 * structure_mask + settings['edit_weight'] * edit + settings['region_weight'] * structure_region
                       + settings['background_weight'] * structure_background)
            loss = loss_6 + loss_24
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite layer evidence loss')
            loss.backward()
            optimizer.step()
            for name, values in ((LOCAL_6, (local_mask, rank, anchor, local_region, local_background)),
                                 (STRUCTURE_24, (structure_mask, edit, structure_region, structure_background))):
                for term, value in zip(totals[name], values):
                    totals[name][term] += value.item()
        losses = {name: {term: value / settings['steps_per_epoch'] for term, value in sums.items()}
                  for name, sums in totals.items()}
        history.append({'losses': losses, 'structure_edits': dict(edits), 'skipped_structure_edits': skipped})
        print(f'Layer additions epoch {epoch + 1}/{settings["epochs"]}: {losses}', flush=True)
    if not any(row['structure_edits'] for row in history):
        raise RuntimeError('Training did not produce any effective structural edits')
    model.additions.eval()
    return {'initial_max_abs_logit_error': initial, 'epochs': history}
