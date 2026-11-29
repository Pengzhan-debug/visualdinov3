"""Single-image score ablations and source-fitted linear fusion."""

from __future__ import annotations

import hashlib

import numpy as np
import torch.nn.functional as F

from utils.scoring import reduce_anomaly_map
from zero_shot.graph import FIXED_PROPAGATION_MODES


POOL_RATIOS = {'0.25': 0.0025, '1': 0.01, '4': 0.04}
REGIONAL_FEATURES = ('z0_topk', 'final_top_0.25pct', 'final_top_1pct', 'final_top_4pct',
                     'final_region_peak')
IMAGE_HEAD_MODES = ('regional', 'joint')


def add_scoring_args(parser):
    parser.add_argument('--legacy_ln_post', action='store_true',
                        help='Use the pretrained LayerNorm as in the original six-group runs')
    parser.add_argument('--z0_mode', default='sum', choices=['sum', 'consistency'])
    parser.add_argument('--topk_ratio', type=float, default=0.01)
    parser.add_argument('--propagation', default='replace', choices=FIXED_PROPAGATION_MODES)
    parser.add_argument('--alpha', type=float, default=0.3)
    parser.add_argument('--topk', type=int, default=8)
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--dino_layer', type=int, default=-1)
    parser.add_argument('--region_window', type=int, default=29,
                        help='Output pixels per side of the local image-score window')


def validate_scoring_args(parser, args):
    if not 0 < args.topk_ratio <= 1:
        parser.error('--topk_ratio must be in (0, 1]')
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha must be in [0, 1]')
    if args.window < 3 or args.window % 2 == 0 or args.topk < 1:
        parser.error('--window must be odd and at least 3, and --topk must be positive')
    if args.region_window < 1:
        parser.error('--region_window must be positive')


def scoring_profile(args, scorer):
    """Identify the frozen pipeline whose features were used to fit the heads."""
    digest = hashlib.sha256()
    with open(args.checkpoint, 'rb') as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b''):
            digest.update(chunk)
    keys = ('z0_mode', 'topk_ratio', 'propagation', 'alpha', 'topk', 'window',
            'dino_layer', 'region_window')
    return {**{key: getattr(args, key) for key in keys},
            'clip_checkpoint_sha256': digest.hexdigest(),
            'image_size': scorer.image_size, 'restored_ln_post': scorer.restored_ln_post}


def pool_scores(clip_out, final_map, region_window, *, diagnostics=False):
    """Pool local evidence without changing the pixel map or using other images."""
    scores = {'z0_topk': clip_out['score']}
    for name, ratio in POOL_RATIOS.items():
        scores[f'final_top_{name}pct'] = float(reduce_anomaly_map(final_map, topk_ratio=ratio))
        if diagnostics:
            scores[f'z0_top_{name}pct'] = float(reduce_anomaly_map(clip_out['map'], topk_ratio=ratio))
    window = min(region_window, *final_map.shape)
    windows = F.avg_pool2d(final_map[None, None], window, stride=max(1, window // 4))
    scores['final_region_peak'] = float(windows.max())
    return scores


def feature_vector(scores, cls_token=None):
    local = np.asarray([scores[name] for name in REGIONAL_FEATURES], dtype=np.float64)
    if cls_token is None:
        return local
    global_features = F.normalize(cls_token.detach().float().reshape(-1), dim=0).cpu().numpy()
    return np.concatenate((local, global_features))


def fit_linear_head(features, labels, c):
    from sklearn.linear_model import LogisticRegression

    # Normalize the map-derived scores across source train. The layer-normalized
    # CLS block is already L2-normalized per image.
    offset = np.zeros(features.shape[1])
    scale = np.ones(features.shape[1])
    n = len(REGIONAL_FEATURES)
    offset[:n] = features[:, :n].mean(axis=0)
    scale[:n] = features[:, :n].std(axis=0)
    scale[scale < 1e-8] = 1.0
    model = LogisticRegression(C=c, class_weight='balanced', max_iter=1000)
    model.fit((features - offset) / scale, labels)
    return {'offset': offset.tolist(), 'scale': scale.tolist(),
            'weight': model.coef_[0].tolist(), 'bias': float(model.intercept_[0])}


def linear_score(head, features):
    return float(np.dot((features - head['offset']) / head['scale'], head['weight']) + head['bias'])
