"""Fit the image-only evidence projection on VisA normal/defect pairs."""

import random

import torch

from zero_shot.saf_boundary import _paired_datasets
from zero_shot.train_saf_full_model import image_rank_loss


def _source_pools(model, datasets, cache, settings, rng):
    pools = {}
    for cls, splits in sorted(datasets.items()):
        ranked = []
        for label, dataset in enumerate(splits):
            rows = []
            indices = rng.sample(range(len(dataset)), min(len(dataset), settings['pool_per_label']))
            for index in indices:
                key = cls, label, index
                if key not in cache:
                    evidence = model.source_evidence(dataset[index]['img'].unsqueeze(0))
                    cache[key] = model.reference_score(evidence), evidence
                rows.append(cache[key])
            ranked.append(sorted(rows, key=lambda row: row[0], reverse=label == 0))
        pools[cls] = ranked
    return pools


def _pairs(pools, classes, hard_count, rng):
    normal, anomaly = pools[rng.choice(classes)]
    hard_normal, hard_anomaly = pools[rng.choice(classes)]
    return (rng.choice(normal), rng.choice(anomaly), rng.choice(hard_normal[:hard_count]),
            rng.choice(hard_anomaly[:hard_count]))


def fit(model, root, groups, settings):
    seed = settings['seed']
    torch.manual_seed(seed)
    pair_rng, pool_rng = random.Random(seed), random.Random(seed + 1)
    datasets = _paired_datasets(model.scorer, root, groups)
    classes = sorted(datasets)
    optimizer = torch.optim.AdamW(model.clue_projection.parameters(), lr=settings['learning_rate'], weight_decay=0.01)
    cache = {}
    history = []
    for epoch in range(settings['epochs']):
        pools = _source_pools(model, datasets, cache, settings, pool_rng)
        model.clue_projection.train()
        totals = {'image_rank': 0., 'image_anchor': 0.}
        for step in range(settings['steps_per_epoch']):
            samples = _pairs(pools, classes, settings['hard_count'], pair_rng)
            reference, features = zip(*samples)
            optimizer.zero_grad(set_to_none=True)
            scores = model.training_scores(features)
            teacher = scores.new_tensor(reference)
            if epoch == 0 and step == 0:
                # Compare the single-image inference path, since training can use a different attention kernel.
                initial = scores.new_tensor([model.adapted_score(item) for item in features])
                torch.testing.assert_close(initial, teacher, rtol=1e-6, atol=1e-5)
                initial_error = float((initial - teacher).abs().max())
            rank, anchor = image_rank_loss(scores, teacher, margin=settings['image_margin'],
                                           keep_fraction=settings['keep_teacher_gap'])
            loss = rank + settings['anchor_weight'] * anchor
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite region relation loss')
            loss.backward()
            optimizer.step()
            totals['image_rank'] += rank.item()
            totals['image_anchor'] += anchor.item()
        losses = {name: value / settings['steps_per_epoch'] for name, value in totals.items()}
        history.append({'losses': losses, 'cached_images': len(cache)})
        print(f'Region relation epoch {epoch + 1}/{settings["epochs"]}: {losses}', flush=True)
    model.clue_projection.eval()
    return {'initial_max_abs_score_error': initial_error, 'epochs': history}
