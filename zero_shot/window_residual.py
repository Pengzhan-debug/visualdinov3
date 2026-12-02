"""Original-resolution window logits for the frozen DINO local head."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from zero_shot.evidence import resize_logits
from zero_shot.pixel_sweep import _digest, _read


WINDOW_PROFILE = 'four_corner_two_thirds_triangular_v1'


def window_boxes(width, height):
    crop_width, crop_height = (2 * width + 2) // 3, (2 * height + 2) // 3
    lefts, tops = sorted({0, width - crop_width}), sorted({0, height - crop_height})
    return [(x, y, x + crop_width, y + crop_height) for y in tops for x in lefts]


def _project_box(box, image_size, map_shape):
    left, top, right, bottom = box
    width, height = image_size
    rows, cols = map_shape
    return (
        left * cols // width, top * rows // height,
        (right * cols + width - 1) // width, (bottom * rows + height - 1) // height,
    )


def _center_weights(length):
    position = (torch.arange(length, dtype=torch.float32) + 0.5) / length
    return (1 - (2 * position - 1).abs()).clamp_min(0.10)


@torch.no_grad()
def window_logits(image, preprocess, dino, evidence, patch_indices, shape):
    """Resize crop logits into the full-image grid and average overlaps."""
    total = torch.zeros(shape, dtype=torch.float32)
    weights = torch.zeros_like(total)
    for box in window_boxes(*image.size):
        left, top, right, bottom = _project_box(box, image.size, shape)
        crop = preprocess(image.crop(box)).unsqueeze(0)
        features = dino.extract(crop)
        logits = evidence.patch_map([features[i] for i in patch_indices])
        rows, cols = bottom - top, right - left
        resized = resize_logits(logits, (rows, cols))[0, 0].cpu()
        weight = _center_weights(rows)[:, None] * _center_weights(cols)[None, :]
        total[top:bottom, left:right] += weight * resized
        weights[top:bottom, left:right] += weight
    return total / weights


def load_window_calibration(path, profile, evidence_path):
    artifact = _read(Path(path))
    if (artifact.get('window_profile') != WINDOW_PROFILE or artifact.get('evidence_profile') != profile
            or artifact.get('evidence_sha256') != _digest(Path(evidence_path))
            or artifact.get('calibration_split') != 'train_normal'):
        raise ValueError('Window calibration must match the frozen evidence head and window profile')
    stats = artifact['statistics']
    if not math.isfinite(stats['mean']) or not math.isfinite(stats['std']) or stats['std'] <= 0:
        raise ValueError('Invalid window calibration statistics')
    return stats
