"""Small, fixed, read-only cross-domain probe. No diagnostic sample enters fitting."""
from collections import defaultdict
import math
import random
from statistics import mean

import torch

from zero_shot.counterfactual import relight, visible
from zero_shot.evidence import patch_score, standardize
from zero_shot.structural_map import STRUCTURE_OPERATIONS, structure_edit


def _measure(model, image):
    from zero_shot.saf_full_model import fused_image_score
    from zero_shot.shared_evidence import propagate_base_map

    (feats, features, tokens), (_, z0, topk) = model.paired_inputs(image[None])
    local, structure = model.head(features)
    cal = model.calibration
    ratio = model.config['patch_ratio']
    patch = standardize(float(patch_score(local, ratio)[0]), cal['patch'])
    relation = standardize(float(model.evidence.relation_score(tokens)[0]), cal['relation'])
    values = dict(local=patch, relation=relation, base=standardize(topk, cal['z0']),
                  structure=standardize(float(patch_score(structure, ratio)[0]), model.structure_stats['pixel']),
                  image=fused_image_score(topk, cal['z0'], patch, relation))
    heat = model.pixel_map_from_propagated((local, structure), propagate_base_map(z0, feats[-1]))
    if not all(map(math.isfinite, values.values())) or not torch.isfinite(heat).all():
        raise RuntimeError('Non-finite intervention prediction')
    return values, heat, feats[-1]


def _compare(clean, shifted, mask, edit=None, shifted_edit=None):
    values = {key + '_drift': abs(score - shifted[0][key]) for key, score in clean[0].items()}
    diff = (clean[1] - shifted[1]).abs()
    values['heat_drift'] = float(diff.mean())
    if mask is not None:
        roi = mask.squeeze(0).bool().cpu()
        if roi.shape != diff.shape:
            roi = torch.nn.functional.interpolate(roi[None, None].float(), diff.shape, mode='nearest')[0, 0].bool()
        if roi.any():
            values['roi_drift'] = float(diff[roi].mean())
        if (~roi).any():
            values['background_drift'] = float(diff[~roi].mean())
    if edit is not None:
        for key in clean[0]:
            d0 = edit[0][key] - clean[0][key]
            d1 = shifted_edit[0][key] - shifted[0][key]
            values.update({key + '_delta_original': d0, key + '_delta_shifted': d1,
                           key + '_effect_gap': abs(d1 - d0),
                           key + '_unresponsive_original': int(abs(d0) <= 1e-6),
                           key + '_unresponsive_shifted': int(abs(d1) <= 1e-6),
                           key + '_both_positive': int(min(d0, d1) > 0)})
        a, b = edit[1] - clean[1], shifted_edit[1] - shifted[1]
        if roi.any():
            values['roi_delta_original'] = float(a[roi].mean())
            values['roi_delta_shifted'] = float(b[roi].mean())
            values['roi_effect_gap'] = float((a - b).abs()[roi].mean())
        if (~roi).any():
            values['background_spill'] = float(((a.abs() + b.abs()) / 2)[~roi].mean())
    return values


@torch.no_grad()
def audit(model, root, groups, mode, settings, limit):
    from VisualAD_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
    from zero_shot.saf_boundary import _dataset

    rng = random.Random(settings['seed'] + 80)
    entries = []
    for _, rows in sorted(groups.items()):
        for label in (0, 1):
            candidates = [r for r in rows if int(r['anomaly']) == label]
            entries.extend(rng.sample(candidates, min(len(candidates), limit)))
    if mode == 'image':
        entries = [dict(r, mask_path='') for r in entries]
    records, normals, accepted = [], 0, 0
    aggregates = defaultdict(list)
    for row, item in zip(entries, _dataset(model.scorer, root, entries)):
        image = item['img']
        clean = _measure(model, image)
        label = int(row['anomaly'])
        record = dict(path=row['img_path'], cls=row['cls_name'], label=label, views={})
        edited = edit = None
        mask = item['img_mask'] > 0.5 if label and mode != 'image' else None
        if not label:
            op = STRUCTURE_OPERATIONS[normals % len(STRUCTURE_OPERATIONS)]
            grid = rng.choice(settings['edit_grids'])
            normals += 1
            edited, candidate = structure_edit(image, clean[2], op, rng, grid=grid)
            record.update(operation=op, grid=grid, pixels=int(candidate.sum()))
            if record['pixels'] >= settings['min_edit_pixels']:
                mask = candidate
                edit = _measure(model, edited)
                accepted += 1
        pair = torch.stack([image, edited] if edit is not None else [image])
        for name, contrast, brightness in [('brightness', 1., 0.85), ('contrast', 0.85, 1.)]:
            views = relight(pair, contrast, brightness, OPENAI_DATASET_MEAN, OPENAI_DATASET_STD)
            shifted = _measure(model, views[0])
            valid = edit is not None and visible(pair, views, mask, settings['min_edit_pixels'])
            values = _compare(clean, shifted, mask, edit if valid else None,
                              _measure(model, views[1]) if valid else None)
            record['views'][name] = values
            for k, v in values.items():
                aggregates[f'{name}/{"real_anomaly" if label else "normal"}/{k}'].append(v)
        records.append(record)
    if not records or len(records) != len(entries):
        raise ValueError('Incomplete V8 diagnostic cohort')
    summary = {key: {'n': len(vals), 'mean': mean(vals)} for key, vals in aggregates.items()}
    print(f'V8 audit: {len(records)} images, {accepted}/{normals} usable original edits', flush=True)
    return {'images': len(records), 'normals': normals, 'original_edits': accepted,
            'summary': summary, 'records': records}
