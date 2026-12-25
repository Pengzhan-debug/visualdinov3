"""V8 paired interventions. Order is clean, edit, relit clean, relit edit."""
import torch
import torch.nn.functional as F


def relight(pair, contrast, brightness, mean, std):
    """Use one affine transform, including the same center, for both images."""
    mu = pair.new_tensor(mean).view(1, 3, 1, 1)
    sigma = pair.new_tensor(std).view(1, 3, 1, 1)
    rgb = pair * sigma + mu
    center = rgb[:1].mean(dim=(-2, -1), keepdim=True)
    shifted = (center + contrast * (rgb - center)) * brightness
    return (shifted.clamp(0, 1) - mu) / sigma


def visible(pair, shifted, mask, minimum):
    # Reject edits erased by clipping. Always use the original mask for supervision.
    before = (pair[1] - pair[0]).abs().amax(0)
    after = (shifted[1] - shifted[0]).abs().amax(0)
    kept = int(((after >= 0.5 * before) & mask.squeeze(0)).sum())
    return kept >= max(minimum, 0.8 * int(mask.sum()))


def effects(scores, margin):
    d0, d1 = scores[1] - scores[0], scores[3] - scores[2]
    return {'effect_gap': (d0 - d1).abs(),
            'sensitivity': (F.relu(margin - d0) + F.relu(margin - d1)) / 2,
            'delta_original': d0, 'delta_shifted': d1}


def intervention_loss(model, normal, edited, mask, original, edit, settings, rng):
    """Reuse the warmup-calibrated F path. Both arms compute the same four views."""
    from VisualAD_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
    from zero_shot.correction import focal_dice_loss
    from zero_shot.evidence import patch_score, resize_logits, standardize
    from zero_shot.saf_full_model import fused_image_score

    span = settings['photometric_span']
    pair = torch.stack((normal, edited))
    shifted = relight(pair, rng.uniform(1 - span, 1 + span), rng.uniform(1 - span, 1 + span),
                      OPENAI_DATASET_MEAN, OPENAI_DATASET_STD)
    if not visible(pair, shifted, mask, settings['min_edit_pixels']):
        return None
    calibration = model.calibration
    with torch.no_grad():
        edited_topk = next(model._z0(edited[None], model.arms))[2]
    evidence = [original, (*edit, edited_topk)]
    structures = []
    for image in shifted:
        with torch.no_grad():
            (_, features, tokens), (_, _, topk) = model.paired_inputs(image[None])
        local, structure = model.head(features)
        structures.append(structure)
        evidence.append((local, model.evidence.relation_score(tokens), topk))

    local, relation, topk = zip(*evidence)
    patch = patch_score(torch.cat(local), model.config['patch_ratio'])
    relation = torch.cat(relation)
    scores = fused_image_score(patch.new_tensor(topk), calibration['z0'],
                               standardize(patch, calibration['patch']),
                               standardize(relation, calibration['relation']))
    # Ordinary supervision on the augmented pair, with no cross-environment comparison.
    aug_mask = focal_dice_loss(resize_logits(torch.cat(structures), mask.shape[-2:]),
                               torch.stack((torch.zeros_like(mask), mask)).to(patch))
    aug_rank = F.softplus(relation[2] - relation[3] + 0.5)
    terms = effects(scores, settings['image_margin'])
    loss = settings['aug_weight'] * (aug_mask + aug_rank)
    if settings['cf_weight']:
        loss = loss + settings['cf_weight'] * (terms['effect_gap'] + terms['sensitivity'])
    return loss, dict(terms, aug_mask=aug_mask, aug_rank=aug_rank)
