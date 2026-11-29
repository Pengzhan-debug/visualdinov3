"""Fit single-image regional and CLS scores on a labeled source manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np

from utils.transforms import get_transform
from zero_shot.dino_extractor import DINOExtractor
from zero_shot.graph import fixed_map
from zero_shot.image_scoring import (
    REGIONAL_FEATURES, add_scoring_args, feature_vector, fit_linear_head,
    pool_scores, scoring_profile, validate_scoring_args,
)
from zero_shot.manifest import ManifestDataset, load_manifest
from zero_shot.scorer import CLIPScorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--source_root', required=True)
    parser.add_argument('--manifest', required=True, help='Source manifest written by zero_shot.manifest')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_train', type=int, default=2000, help='Training image limit (0 uses all)')
    parser.add_argument('--c', type=float, default=0.1, help='Inverse L2 regularization strength')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', required=True)
    add_scoring_args(parser)
    args = parser.parse_args()
    validate_scoring_args(parser, args)
    if args.max_train < 0 or args.max_train == 1 or not 0 < args.c < float('inf'):
        parser.error('--max_train must be 0 or at least 2, and --c must be finite and positive')

    manifest = load_manifest(args.manifest)
    if manifest.get('source') is not True or not manifest.get('train') or not manifest.get('val'):
        raise ValueError('Image heads require a source manifest with train and val entries')
    if {e['img_path'] for e in manifest['train']}.intersection(e['img_path'] for e in manifest['val']):
        raise ValueError('Source train and val paths overlap')
    normal = [entry for entry in manifest['train'] if int(entry['anomaly']) == 0]
    anomaly = [entry for entry in manifest['train'] if int(entry['anomaly']) == 1]
    if not normal or not anomaly:
        raise ValueError('Source train must contain normal and anomalous images')
    if args.max_train and len(normal) + len(anomaly) > args.max_train:
        rng = random.Random(args.seed)
        anomaly_count = min(len(anomaly), max(args.max_train // 2, args.max_train - len(normal)))
        normal = rng.sample(normal, args.max_train - anomaly_count)
        anomaly = rng.sample(anomaly, anomaly_count)

    scorer = CLIPScorer(args.checkpoint, device=args.device, restore_ln_post=not args.legacy_ln_post)
    dino = DINOExtractor(layers=scorer.features_list, device=args.device)
    preprocess, target_transform = get_transform(SimpleNamespace(image_size=scorer.image_size), mask_nearest=True)
    dataset = ManifestDataset(args.source_root, normal + anomaly, preprocess, target_transform)
    features, labels = [], []
    for index, item in enumerate(dataset, 1):
        image = item['img'].unsqueeze(0)
        clip_out = scorer.predict(image, z0_mode=args.z0_mode, topk_ratio=args.topk_ratio)
        feat = dino.extract(image)[args.dino_layer]
        final_map = fixed_map(clip_out['map'], feat, mode=args.propagation,
                              alpha=args.alpha, k=args.topk, window=args.window)
        scores = pool_scores(clip_out, final_map, args.region_window)
        features.append(feature_vector(scores, clip_out['cls_token']))
        labels.append(item['anomaly'])
        if index % 100 == 0 or index == len(dataset):
            print(f'Extracted {index}/{len(dataset)} source training images', flush=True)

    features = np.stack(features)
    regional = features[:, :len(REGIONAL_FEATURES)]
    heads = {'regional': fit_linear_head(regional, labels, args.c),
             'joint': fit_linear_head(features, labels, args.c)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'image_head.json'
    path.write_text(json.dumps({'profile': scoring_profile(args, scorer), 'heads': heads,
                                'train_config': vars(args), 'train_count': len(labels)}, indent=2),
                    encoding='utf-8')
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
