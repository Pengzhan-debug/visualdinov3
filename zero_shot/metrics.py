"""Metrics for the bank-free zero-shot pipeline.

Differences from ``utils.metrics``:
  * AUPRO is integrated over a *fixed* FPR window ``[0, expect_fpr]`` and
    divided by ``expect_fpr`` (the plan fixes 0-0.30).  The legacy helper
    normalises by whatever FPR range it happens to sample.
  * Every metric is computed per class and macro-averaged by the caller.

Masks / maps are numpy arrays shaped ``[N, H, W]`` (masks bool/uint8, maps
float).  Labels are ``[N]`` with 0=normal, 1=anomaly.
"""

from __future__ import annotations

import numpy as np
from skimage import measure
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def _two_classes(y):
    return y.size > 0 and np.min(y) != np.max(y)


def cal_aupro_fixed(masks, amaps, expect_fpr=0.30, max_step=200):
    """Area under the PRO curve over a fixed FPR interval ``[0, expect_fpr]``.

    Integrates PRO(FPR) dFPR over ``[0, expect_fpr]`` and divides by
    ``expect_fpr`` so runs with different score ranges are comparable.
    """
    masks = np.asarray(masks).astype(bool)
    amaps = np.asarray(amaps, dtype=np.float64)
    if masks.sum() == 0:
        return 0.0

    # Pre-label anomaly regions once.
    regions_per_img = []
    for m in masks:
        if m.sum() == 0:
            regions_per_img.append([])
            continue
        lab = measure.label(m)
        regions_per_img.append([r.coords for r in measure.regionprops(lab)])

    min_th, max_th = amaps.min(), amaps.max()
    if max_th - min_th < 1e-12:
        return 0.0
    # Threshold descending: high -> few positives (fpr~0), low -> all positives.
    ths = np.linspace(max_th, min_th, max_step)
    total_fp = np.sum(~masks)
    fprs, pros = [], []
    for th in ths:
        binm = amaps > th
        pro = []
        for i, coords_list in enumerate(regions_per_img):
            for coords in coords_list:
                pro.append(binm[i][coords[:, 0], coords[:, 1]].mean())
        pros.append(float(np.mean(pro)) if pro else 0.0)
        fprs.append(float(binm[~masks].sum()) / float(total_fp) if total_fp > 0 else 0.0)

    fprs = np.asarray(fprs)
    pros = np.asarray(pros)
    order = np.argsort(fprs)
    fprs, pros = fprs[order], pros[order]
    # Collapse duplicate FPRs (keep the larger PRO seen at that FPR).
    uf, inv = np.unique(fprs, return_inverse=True)
    up = np.zeros_like(uf)
    for i, g in enumerate(inv):
        up[g] = max(up[g], pros[i])

    grid = np.linspace(0.0, expect_fpr, 100)
    pro_grid = np.interp(grid, uf, up, left=0.0, right=float(up[-1]))
    trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    return float(trapz(pro_grid, grid) / expect_fpr)


def pixel_metrics(masks, amaps, masks_eval=None, *, pro_mode='fixed'):
    """Pixel AUROC / F1 / AP on flattened maps.

    ``masks`` and ``amaps`` must share shape; ``masks_eval`` optionally gives the
    eval-resolution masks used for AUPRO (defaults to ``masks``).
    """
    gt = np.asarray(masks).ravel().astype(np.int64)
    pr = np.asarray(amaps, dtype=np.float64).ravel()
    if not _two_classes(gt):
        return dict(auroc=0.0, f1=0.0, ap=0.0, aupro=0.0)
    auroc = roc_auc_score(gt, pr)
    ap = average_precision_score(gt, pr)
    prec, rec, _ = precision_recall_curve(gt, pr)
    f1 = float(np.max(2 * (prec * rec) / (prec + rec + 1e-8)))
    pro_masks = masks if masks_eval is None else masks_eval
    if pro_mode == 'visualad':
        from utils.metrics import cal_pro_score
        pro_maps = np.asarray(amaps, dtype=np.float64)
        aupro = cal_pro_score(np.asarray(pro_masks, dtype=np.uint8), pro_maps) if np.ptp(pro_maps) > 0 else 0.0
    else:
        aupro = cal_aupro_fixed(pro_masks, amaps)
    return dict(auroc=float(auroc), f1=f1, ap=float(ap), aupro=float(aupro))


def sample_metrics(labels, scores):
    y = np.asarray(labels).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not _two_classes(y):
        return dict(auroc=0.0, f1=0.0, ap=0.0)
    auroc = roc_auc_score(y, s)
    ap = average_precision_score(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    f1 = float(np.max(2 * (prec * rec) / (prec + rec + 1e-8)))
    return dict(auroc=float(auroc), f1=f1, ap=float(ap))


def summarize(per_class):
    """Macro-average a list of metric dicts (pixel + sample)."""
    keys = per_class[0].keys()
    return {k: float(np.mean([d[k] for d in per_class])) for k in keys}


__all__ = ["cal_aupro_fixed", "pixel_metrics", "sample_metrics", "summarize"]
