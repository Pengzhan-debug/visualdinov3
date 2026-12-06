"""Fine-tune SAF on the deployed image score and small-defect heatmap coverage."""

from collections import Counter
from copy import deepcopy
from math import ceil
import random

import numpy as np
from scipy.ndimage import find_objects, label
import torch
import torch.nn.functional as F

from utils.loss import BinaryDiceLoss, FocalLoss
from utils.scoring import reduce_anomaly_map
from utils.training_utils import compute_segmentation_loss
from zero_shot.region_audit import REGION_COVERAGE, SMALL_REGION_FRACTION
from zero_shot.saf_boundary import _paired_datasets, _sample_pairs, _save_saf
from zero_shot.saf_full_model import fused_image_score, fused_pixel_map
from zero_shot.saf_image_mining import ScoredImage, image_pair_pools, sample_image_pair
from zero_shot.saf_prototype_margin import prototype_margin_loss


def image_rank_loss(scores, teacher_scores, *, margin, keep_fraction):
    """Rank same-class anomaly/normal pairs and retain the teacher's strong separations."""
    gap = scores[1::2] - scores[0::2]
    teacher_gap = (teacher_scores[1::2] - teacher_scores[0::2]).detach()
    protected = teacher_gap >= margin
    drift = F.relu(keep_fraction * teacher_gap - gap)
    anchor = (drift * protected).sum() / protected.sum().clamp_min(1)
    return F.softplus(margin - gap).mean(), anchor


def small_region_loss(maps, masks, *, margin, background_fraction):
    """Rank each small component's coverage cutoff above the high-score background tail."""
    pair_losses = []
    for normal, anomaly, mask in zip(maps[0::2], maps[1::2], masks[1::2]):
        mask_np = mask.numpy()
        components, _ = label(mask_np, structure=np.ones((3, 3), dtype=bool))
        coverage_scores = []
        for index, box in enumerate(find_objects(components), 1):
            region = components[box] == index
            area = int(region.sum())
            if area < SMALL_REGION_FRACTION * mask_np.size:
                values = anomaly[box][torch.from_numpy(region)]
                count = ceil(REGION_COVERAGE * area)
                coverage_scores.append(values.topk(count, sorted=True).values[-1])
        if coverage_scores:
            background = torch.cat((normal[::4, ::4].flatten(), anomaly[::4, ::4][~mask[::4, ::4]]))
            count = ceil(background_fraction * background.numel())
            tail = background.topk(count, sorted=False).values.mean()
            pair_losses.append(F.relu(margin + tail - torch.stack(coverage_scores)).mean())
    return torch.stack(pair_losses).mean() if pair_losses else maps.sum() * 0.0


@torch.no_grad()
def _mine_epoch(model, datasets, adapter, stats, settings, rng):
    mining = settings['image_mining']
    teacher = model.arms['frozen']
    reference = model.calibration['z0']
    pools, summary = {}, {}
    for cls, pair_datasets in sorted(datasets.items()):
        samples = []
        for dataset in pair_datasets:
            rows = []
            indices = rng.sample(range(len(dataset)), min(len(dataset), mining['images_per_label']))
            for index in indices:
                image = dataset[index]['img'].unsqueeze(0)
                _, _, patch, relation = model._dino_evidence(image)
                scores = {name: raw for name, _, raw in model._z0(image, {'teacher': teacher, 'student': adapter})}
                rows.append(ScoredImage(index, patch, relation,
                                        fused_image_score(scores['teacher'], reference, patch, relation),
                                        fused_image_score(scores['student'], stats, patch, relation)))
            samples.append(rows)
        normal, anomaly = samples
        pools[cls], reversals = image_pair_pools(normal, anomaly, teacher_margin=settings['image_margin'],
                                                 shortlist=mining['shortlist'])
        summary[cls] = {'normals': len(normal), 'anomalies': len(anomaly), 'reversals': reversals}
    return pools, summary


def _mined_image_scores(scorer, datasets, pair, adapter, stats):
    images = torch.stack([ds[row.index]['img'] for ds, row in zip(datasets, pair)])
    encoded = scorer.encode_layers(images)
    z0 = scorer.z0([amap.cpu() for _, amap, _ in scorer.layer_predictions(encoded, adapter)])
    patch = torch.tensor([row.patch for row in pair], dtype=torch.float64)
    relation = torch.tensor([row.relation for row in pair], dtype=torch.float64)
    teacher = torch.tensor([row.teacher for row in pair], dtype=torch.float64)
    return fused_image_score(reduce_anomaly_map(z0).double(), stats, patch, relation), teacher


def fit(model, checkpoint, output, root, groups, calibration, settings):
    """Train SAF with the recorded pixel sampler and optimizer budget."""
    seed = settings['seed']
    torch.manual_seed(seed)
    rng = random.Random(seed)
    mining = settings.get('image_mining')
    mining_rng = random.Random(seed + 1)
    scorer = model.scorer
    teacher = model.arms['frozen']
    adapter = deepcopy(teacher).requires_grad_(True)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=settings['learning_rate'], weight_decay=0.01)
    datasets = _paired_datasets(scorer, root, groups)
    classes = sorted(datasets)
    focal, dice = FocalLoss(), BinaryDiceLoss()
    reference = model.calibration['z0']
    stats = model.z0_statistics(root, calibration, {'student': adapter.eval()})['student']
    initial_stats = stats
    history = []
    for epoch in range(settings['epochs']):
        if mining:
            pools, mined = _mine_epoch(model, datasets, adapter.eval(), stats, settings, mining_rng)
            used = Counter()
        adapter.train()
        totals = dict.fromkeys(('segmentation', 'image_rank', 'image_anchor', 'patch_margin', 'small_region'), 0.0)
        for _ in range(settings['steps_per_epoch']):
            items = _sample_pairs(datasets, classes, rng, settings['pairs_per_step'])
            images = torch.stack([item['img'] for item in items])
            masks = torch.stack([item['img_mask'][0] for item in items]) > 0.5
            masks_device = masks.to(scorer.device, dtype=torch.float32)
            encoded = scorer.encode_layers(images)
            p, q, pixel = zip(*(model.frozen_evidence(image.unsqueeze(0)) for image in images))
            patch, relation = torch.tensor(p, dtype=torch.float64), torch.tensor(q, dtype=torch.float64)
            with torch.no_grad():
                teacher_margins = [margin for _, margin, _ in scorer.layer_patch_margins(encoded, teacher)]
                teacher_z0 = scorer.z0([scorer.map_from_patch_margin(margin).cpu() for margin in teacher_margins])
                teacher_scores = fused_image_score(reduce_anomaly_map(teacher_z0).double(), reference, patch, relation)

            optimizer.zero_grad(set_to_none=True)
            margins = [margin for _, margin, _ in scorer.layer_patch_margins(encoded, adapter)]
            maps = [scorer.map_from_patch_margin(margin).float() for margin in margins]
            z0 = scorer.z0([amap.cpu() for amap in maps])
            scores = fused_image_score(reduce_anomaly_map(z0).double(), stats, patch, relation)
            if mining:
                cls = items[-1]['cls_name']
                kind, pair = sample_image_pair(pools[cls], mining_rng)
                hard_scores, hard_teacher = _mined_image_scores(scorer, datasets[cls], pair, adapter, stats)
                scores = torch.cat((scores[:-2], hard_scores))
                teacher_scores = torch.cat((teacher_scores[:-2], hard_teacher))
                used[kind] += 1
            rank, anchor = image_rank_loss(scores, teacher_scores, margin=settings['image_margin'],
                                           keep_fraction=settings['keep_teacher_gap'])
            probabilities = [amap.sigmoid() for amap in maps]
            segmentation = compute_segmentation_loss(
                [torch.stack((1 - prob, prob), dim=1) for prob in probabilities], masks_device, focal, dice)
            patch_margin = torch.stack([
                prototype_margin_loss(pred, ref, masks_device, margin=settings['prototype_margin'],
                                      hard_patches=settings['hard_patches'],
                                      minimum_patch_coverage=settings['minimum_patch_coverage'])
                for pred, ref in zip(margins, teacher_margins)
            ]).mean()
            heatmaps = torch.stack([fused_pixel_map(amap, *evidence) for amap, evidence in zip(z0, pixel)])
            region = small_region_loss(heatmaps, masks, margin=settings['region_margin'],
                                       background_fraction=settings['background_fraction'])
            image = rank + settings['anchor_weight'] * anchor
            loss = (segmentation + image.to(scorer.device, dtype=torch.float32)
                    + settings['patch_margin_weight'] * patch_margin
                    + settings['small_region_weight'] * region.to(scorer.device))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite full-model SAF loss')
            loss.backward()
            optimizer.step()
            for key, value in zip(totals, (segmentation, rank, anchor, patch_margin, region)):
                totals[key] += value.item()
        used_stats = stats
        stats = model.z0_statistics(root, calibration, {'student': adapter.eval()})['student']
        losses = {key: value / settings['steps_per_epoch'] for key, value in totals.items()}
        epoch_record = {'losses': losses, 'used_z0': used_stats, 'end_z0': stats}
        if mining:
            epoch_record['image_mining'] = {'classes': mined, 'used_pairs': dict(used)}
            print(f'Hard image pairs epoch {epoch + 1}: {dict(used)}', flush=True)
        history.append(epoch_record)
        print(f'Full-model SAF epoch {epoch + 1}/{settings["epochs"]}: {losses}', flush=True)
    _save_saf(checkpoint, {'student': adapter}, {'student': output}, scorer.features_list)
    return {'initial_z0': initial_stats, 'final_z0': stats, 'epochs': history}
