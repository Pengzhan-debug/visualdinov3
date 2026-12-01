"""Select the positive-residual gate strength on source validation only."""

from __future__ import annotations

import argparse
from pathlib import Path

from zero_shot.cross_domain import _evaluate
from zero_shot.pixel_sweep import IMAGE_WEIGHTS, _assert_fixed_scores, _digest, _read, _write


FPRS = [0.01, 0.04]
RANKING_METRICS = ('px_auroc', 'px_ap', 'px_aupro')


def assess(reference, candidate):
    """Check rank metrics and recall before considering boundary improvement."""
    points = candidate['matched_fpr_audit']['operating_points']
    failures = [metric for metric in RANKING_METRICS
                if candidate['mean'][metric] < reference['mean'][metric] - 0.001]
    for point in points:
        rate = point['requested_fpr']
        if abs(point['background_fpr'] - point['reference_background_fpr']) > 0.001:
            failures.append(f'FPR match at {rate:g}')
        recall, baseline = point['small_region_recall'], point['reference_small_region_recall']
        if recall is None or baseline is None or recall < baseline - 0.005:
            failures.append(f'small defect recall at {rate:g}')
    primary = points[0]
    boundary, before = primary['candidate_boundary_f1'], primary['baseline_boundary_f1']
    if boundary is None or before is None or boundary <= before:
        failures.append('boundary F1 at 1%')
    fpr, before_fpr = primary['candidate_boundary_background_fpr'], primary['baseline_boundary_background_fpr']
    if fpr is None or before_fpr is None or fpr > before_fpr:
        failures.append('boundary background FPR at 1%')
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--evidence_ckpt', required=True, type=Path)
    p.add_argument('--source_root', required=True, type=Path)
    p.add_argument('--source_manifest', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    manifest = _read(a.source_manifest)
    if manifest.get('source') is not True or not manifest.get('val'):
        p.error('Expected a source manifest with a nonempty validation split')

    provenance = {'checkpoint_sha256': _digest(a.checkpoint), 'evidence_sha256': _digest(a.evidence_ckpt),
                  'source_manifest_sha256': _digest(a.source_manifest)}
    common = {'checkpoint': str(a.checkpoint.resolve()), 'evidence_ckpt': str(a.evidence_ckpt.resolve()),
              'target_root': str(a.source_root.resolve()), 'manifest': str(a.source_manifest.resolve()),
              'split': 'val', 'variant': 'a1', 'propagation': 'replace', 'image_score': 'evidence', **IMAGE_WEIGHTS,
              'pixel_weight': 0.5, 'device': a.device, 'pro_mode': 'visualad'}
    baseline = _evaluate(a.out / 'ungated', common, {}, provenance)
    rows = []
    for strength in (0.25, 0.5):
        options = {'pixel_gate_strength': strength, 'matched_fpr': FPRS, 'matched_fpr_reference': 'ungated'}
        result = _evaluate(a.out / f'gate_{strength:g}', common, options, provenance)
        _assert_fixed_scores(baseline, result)
        failures = assess(baseline, result)
        rows.append({'strength': strength, 'mean': result['mean'], 'rejection_reasons': failures,
                     'operating_points': result['matched_fpr_audit']['operating_points']})
    eligible = [row for row in rows if not row['rejection_reasons']]
    selected = max(eligible,
                   key=lambda row: (row['operating_points'][0]['candidate_boundary_f1'], row['mean']['px_aupro'],
                                    -row['strength']), default={'strength': 0.0})
    path = a.out / 'selection.json'
    _write(path, {**provenance, 'source_root': common['target_root'], 'split': 'val',
                  'selected_strength': selected['strength'], 'ungated': baseline['mean'], 'candidates': rows})
    print(f"Selected gate strength {selected['strength']:g} on source validation -> {path}")


if __name__ == '__main__':
    main()
