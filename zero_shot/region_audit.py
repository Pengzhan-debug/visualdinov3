"""Paired defect-region diagnostics at source-calibrated thresholds."""

from collections import Counter

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects, label


REGION_COVERAGE = 0.25
SMALL_REGION_FRACTION = 0.005


def _boundary_f1(pred, truth, tolerance=2):
    if not pred.any() or not truth.any():
        return 0.0
    precision = (distance_transform_edt(~truth)[pred] <= tolerance).mean()
    recall = (distance_transform_edt(~pred)[truth] <= tolerance).mean()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


class RegionAudit:
    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.counts = Counter()

    def update(self, mask, baseline, candidate):
        base = baseline > self.thresholds['baseline']
        pred = candidate > self.thresholds['candidate']
        self.counts['background_pixels'] += int((~mask).sum())
        self.counts['background_false_positives'] += int(pred[~mask].sum())
        if not mask.any():
            return

        base_boundary = base & ~binary_erosion(base)
        pred_boundary = pred & ~binary_erosion(pred)
        components, _ = label(mask, structure=np.ones((3, 3), dtype=bool))
        for index, bbox in enumerate(find_objects(components), 1):
            pixels = components[bbox] == index
            base_hit = base[bbox][pixels].mean() >= REGION_COVERAGE
            pred_hit = pred[bbox][pixels].mean() >= REGION_COVERAGE
            self.counts['regions'] += 1
            self.counts['detected'] += int(pred_hit)
            if pixels.sum() < SMALL_REGION_FRACTION * mask.size:
                self.counts['small_regions'] += 1
                self.counts['small_baseline_detected'] += int(base_hit)
                self.counts['small_detected'] += int(pred_hit)
            if not base_hit:
                self.counts['baseline_missed'] += 1
                self.counts['recovered'] += int(pred_hit)
                continue

            self.counts['baseline_detected'] += 1
            self.counts['lost'] += int(not pred_hit)
            ys, xs = bbox
            y0, x0, y1, x1 = ys.start, xs.start, ys.stop, xs.stop
            roi = (slice(max(0, y0 - 8), y1 + 8), slice(max(0, x0 - 8), x1 + 8))
            truth = components[roi] == index
            truth_boundary = truth & ~binary_erosion(truth)
            self.counts['base_boundary_f1'] += _boundary_f1(base_boundary[roi], truth_boundary)
            self.counts['candidate_boundary_f1'] += _boundary_f1(pred_boundary[roi], truth_boundary)
            outside = ~mask[roi]
            self.counts['boundary_background_pixels'] += int(outside.sum())
            self.counts['base_boundary_fp'] += int(base[roi][outside].sum())
            self.counts['candidate_boundary_fp'] += int(pred[roi][outside].sum())

    def summary(self):
        n = self.counts

        def divide(numerator, denominator):
            return n[numerator] / n[denominator] if n[denominator] else None

        return {
            'counts': dict(n),
            'region_recall': divide('detected', 'regions'),
            'small_region_recall': divide('small_detected', 'small_regions'),
            'recovered_rate': divide('recovered', 'baseline_missed'),
            'lost_rate': divide('lost', 'baseline_detected'),
            'baseline_boundary_f1': divide('base_boundary_f1', 'baseline_detected'),
            'candidate_boundary_f1': divide('candidate_boundary_f1', 'baseline_detected'),
            'baseline_boundary_background_fpr': divide('base_boundary_fp', 'boundary_background_pixels'),
            'candidate_boundary_background_fpr': divide('candidate_boundary_fp', 'boundary_background_pixels'),
            'background_fpr': divide('background_false_positives', 'background_pixels'),
        }


def matched_fpr_audit(cache_paths, rates, stride=4, *, reference_key='reference', candidate_key='candidate'):
    """Estimate pooled background quantiles, then audit full-resolution paired maps."""
    cuts = {}
    for key in (reference_key, candidate_key):
        samples = []
        for path in cache_paths:
            with np.load(path, allow_pickle=False) as maps:
                background = ~maps['masks'][:, ::stride, ::stride]
                samples.append(maps[key][:, ::stride, ::stride][background])
        scores = np.concatenate(samples)
        if not scores.size or not np.isfinite(scores).all():
            raise ValueError('Matched FPR requires finite background scores')
        cuts[key] = np.quantile(scores, [1 - rate for rate in rates], overwrite_input=True)
        del samples, scores

    audits = [RegionAudit({'baseline': float(reference), 'candidate': float(candidate)})
              for reference, candidate in zip(cuts[reference_key], cuts[candidate_key])]
    reference_fp = [0] * len(audits)
    for path in cache_paths:
        with np.load(path, allow_pickle=False) as maps:
            for mask, reference, candidate in zip(maps['masks'], maps[reference_key], maps[candidate_key]):
                background = reference[~mask]
                for i, audit in enumerate(audits):
                    reference_fp[i] += int((background > audit.thresholds['baseline']).sum())
                    audit.update(mask, reference, candidate)

    rows = []
    for rate, fp, audit in zip(rates, reference_fp, audits):
        summary = audit.summary()
        counts = audit.counts
        rows.append({
            'requested_fpr': rate,
            'thresholds': audit.thresholds,
            'reference_background_fpr': fp / counts['background_pixels'],
            'reference_region_recall': counts['baseline_detected'] / counts['regions'] if counts['regions'] else None,
            'reference_small_region_recall': (counts['small_baseline_detected'] / counts['small_regions']
                                              if counts['small_regions'] else None),
            **summary,
        })
    return {'background_sampling_stride': stride, 'operating_points': rows}
