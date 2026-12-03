"""Compare two structural head layer choices on a shared VisA and MVTec protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

from zero_shot.pixel_sweep import _read, _write


TARGET_SIGNATURE = ('manifest_sha256', 'checkpoint_sha256', 'structured_sha256')
REAL_IMAGE_METRICS = ('auroc', 'ap')


def _check_training(before, after):
    def details(run):
        layer_pair = run.get('structure_layers', run['inputs'].get('layers', [18, 24]))
        base_inputs = {k: v for k, v in run['inputs'].items() if k != 'layers'}
        return layer_pair, base_inputs

    reference, before_inputs = details(before)
    candidate, after_inputs = details(after)
    if reference == candidate or before_inputs != after_inputs:
        raise ValueError('Layer studies need different layer pairs and identical remaining training inputs')
    if before.get('edit_donor_layer', 24) != after.get('edit_donor_layer', 24):
        raise ValueError('The layer studies selected edit donors from different DINO layers')
    for key in ('training_classes', 'calibration_paths', 'edit_operation_counts', 'skipped_edits'):
        if before[key] != after[key]:
            raise ValueError(f'The layer studies differ in {key}')
    return reference, candidate


def _delta(before, after):
    return {key: 100 * (value - before[key]) for key, value in after.items()}


def _source_grid(left, right, branch):
    rows = []
    before = {row['weight']: row for row in left[f'{branch}_candidates']}
    after = {row['weight']: row for row in right[f'{branch}_candidates']}
    if before.keys() != after.keys() or before[0.0]['mean'] != after[0.0]['mean']:
        raise ValueError(f'The source {branch} baseline or weight grid changed')
    for weight, a in after.items():
        b = before[weight]
        row = {'weight': weight, 'reference': b['mean'], 'candidate': a['mean'],
               'delta_pp': _delta(b['mean'], a['mean']),
               'reference_qualifies': b['qualifies'], 'candidate_qualifies': a['qualifies']}
        if branch == 'image':
            if b['real_classes'].keys() != a['real_classes'].keys():
                raise ValueError('Source holdout classes differ')
            row['real_image_delta_pp_by_class'] = {
                cls: _delta(b['real_classes'][cls], {key: values[key] for key in REAL_IMAGE_METRICS})
                for cls, values in a['real_classes'].items()
            }
        rows.append(row)
    return rows


def _target_inputs(run, comparison):
    if 'target_inputs' in comparison:
        return comparison['target_inputs']
    # The original 18+24 run recorded hashes in the evaluation receipt.
    if comparison['variant']:
        directory = run / 'candidate'
    else:
        directory = Path(comparison['reused_baseline']) if comparison['reused_baseline'] else run / 'baseline'
    return _read(directory / 'inputs.json')['inputs']


def _target_summary(ref_dir, cand_dir):
    ref, cand = [_read(directory / 'comparison.json') for directory in (ref_dir, cand_dir)]
    before_inputs, after_inputs = _target_inputs(ref_dir, ref), _target_inputs(cand_dir, cand)
    if ref['baseline'] != cand['baseline'] or any(before_inputs[key] != after_inputs[key] for key in TARGET_SIGNATURE):
        raise ValueError('MVTec layer runs must share the exact baseline, checkpoint and target manifest')

    def summary(comparison):
        model = comparison['variant']
        return {'mean': model['mean'] if model else comparison['baseline'],
                'weights': {'image': comparison['source_image_weight'], 'pixel': comparison['source_pixel_weight']},
                'passed': comparison['passed'],
                'matched_fpr_audit': model.get('matched_fpr_audit') if model else None}

    before, after = summary(ref), summary(cand)
    ref_classes = (ref['variant'] or {}).get('per_class_delta_pp', {})
    cand_classes = (cand['variant'] or {}).get('per_class_delta_pp', {})
    if ref_classes and cand_classes and ref_classes.keys() != cand_classes.keys():
        raise ValueError('MVTec classes differ between the layer runs')
    # Both runs express per-class changes relative to the same base model.
    class_deltas = {
        cls: {key: cand_classes.get(cls, {}).get(key, 0.0) - ref_classes.get(cls, {}).get(key, 0.0)
              for key in (cand_classes.get(cls) or ref_classes[cls])}
        for cls in sorted(ref_classes.keys() | cand_classes.keys())
    }
    return {'reference': before, 'candidate': after, 'delta_pp': _delta(before['mean'], after['mean']),
            'per_class_delta_pp': class_deltas,
            'same_selected_weights': before['weights'] == after['weights']}


def compare_runs(reference, candidate, *, source_only=False):
    ref, cand = [_read(run / 'source' / 'training.json') for run in (reference, candidate)]
    ref_layers, cand_layers = _check_training(ref, cand)
    left, right = [_read(run / 'source' / 'selection.json') for run in (reference, candidate)]
    for training, selection in ((ref, left), (cand, right)):
        if (training['structure_sha256'] != selection['inputs']['structure_sha256']
                or selection['split'] != 'val' or training['holdout_classes'] != selection['holdout_classes']):
            raise ValueError('Source selection does not match its training run and validation classes')
    report = {'reference_layers': ref_layers, 'candidate_layers': cand_layers,
              'holdout_classes': cand['holdout_classes'],
              'source': {branch: {'reference_weight': left[f'{branch}_weight'],
                                  'candidate_weight': right[f'{branch}_weight'],
                                  'matched_weight_grid': _source_grid(left, right, branch)}
                         for branch in ('image', 'pixel')}}
    if not source_only:
        report['mvtec'] = _target_summary(reference / 'mvtec', candidate / 'mvtec')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True, help='Run directory for the 18+24 head')
    parser.add_argument('--candidate', type=Path, required=True, help='Run directory for the 12+18 head')
    parser.add_argument('--source_only', action='store_true', help='Compare VisA before running MVTec')
    args = parser.parse_args()
    report = compare_runs(args.reference, args.candidate, source_only=args.source_only)
    path = args.candidate / ('source_layer_comparison.json' if args.source_only else 'layer_comparison.json')
    _write(path, report)
    print(f'Structural layer comparison -> {path}')


if __name__ == '__main__':
    main()
