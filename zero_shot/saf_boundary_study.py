"""Run a paired, training-only SAF boundary experiment on VisA and MVTec."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from zero_shot.pixel_sweep import _digest, _read, _write


GUARDRAILS = ('smp_auroc', 'smp_ap', 'px_auroc', 'px_ap', 'px_aupro')
EPSILON = 1e-10


def _groups(root, entries, classes=None):
    groups = {}
    paths = set()
    for item in entries:
        cls = item['cls_name']
        if classes is not None and cls not in classes:
            continue
        path = item['img_path']
        if path in paths:
            raise ValueError(f'Duplicate manifest image: {path}')
        paths.add(path)
        if int(item['anomaly']) and (not item.get('mask_path') or not (root / item['mask_path']).is_file()):
            raise ValueError(f'Expected a mask for {path}')
        groups.setdefault(cls, []).append(item)
    if not groups or (classes is not None and set(groups) != set(classes)):
        raise ValueError('Manifest does not contain all requested classes')
    for cls, rows in groups.items():
        if {int(item['anomaly']) for item in rows} != {0, 1}:
            raise ValueError(f'Expected normal and abnormal items for {cls}')
    return groups


def _delta(before, after):
    return {key: 100 * (value - before[key]) for key, value in after.items()}


def _select(result):
    means = result['means']
    candidate = means['directional']
    failures = [
        f'{key} fell relative to {name}'
        for name in ('frozen', 'control')
        for key in GUARDRAILS
        if candidate[key] < means[name][key] - EPSILON
    ]
    point = result['directional_vs_control_matched_fpr']['operating_points'][0]
    if abs(point['background_fpr'] - point['reference_background_fpr']) > 0.001:
        failures.append('The reference and candidate did not match the background FPR')
    for metric in ('boundary_f1', 'boundary_background_fpr'):
        before, after = point['baseline_' + metric], point['candidate_' + metric]
        improves = (before is not None and after is not None and
                    (after > before + EPSILON if metric == 'boundary_f1' else after <= before + EPSILON))
        if not improves:
            failures.append(f'{metric} did not meet the 1% FPR criterion')
    before, after = point['reference_small_region_recall'], point['small_region_recall']
    if before is None or after is None or after < before - EPSILON:
        failures.append('Small-defect recall fell or was unavailable at 1% FPR')
    return {'selected': 'directional' if not failures else 'frozen',
            'rejection_reasons': failures, 'means': means,
            'directional_minus_frozen_pp': _delta(means['frozen'], candidate),
            'directional_minus_control_pp': _delta(means['control'], candidate),
            'directional_vs_control_matched_fpr': result['directional_vs_control_matched_fpr']}


def _evaluate(path, checkpoint, outputs, data_root, groups, signatures, device):
    if path.exists():
        saved = _read(path)
        if saved['inputs'] != signatures:
            raise ValueError(f'Evaluation inputs changed for {path}. Use a new output directory.')
        return saved

    from zero_shot.saf_boundary import evaluate

    result = evaluate(checkpoint, outputs, data_root, groups, path.parent, device)
    result['inputs'] = signatures
    _write(path, result)
    return result


def _passes_target(delta):
    return (delta['smp_auroc'] > EPSILON and delta['px_auroc'] > EPSILON
            and delta['px_ap'] >= -EPSILON and delta['px_aupro'] >= -EPSILON)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--source_root', required=True, type=Path)
    p.add_argument('--source_manifest', required=True, type=Path)
    p.add_argument('--holdout_classes', nargs='+', default=['capsules', 'macaroni2', 'pcb2'])
    p.add_argument('--target_root', type=Path)
    p.add_argument('--target_manifest', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--source_only', action='store_true', help='Train and choose on VisA without opening the target')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--steps_per_epoch', type=int, default=150)
    p.add_argument('--pairs_per_step', type=int, default=2)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--boundary_weight', type=float, default=0.5)
    p.add_argument('--boundary_radius', type=int, default=7)
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    if min(a.epochs, a.steps_per_epoch, a.pairs_per_step, a.boundary_radius) < 1:
        p.error('Epochs, steps, pairs and boundary radius must be positive')
    if any(not math.isfinite(w) or w <= 0 for w in (a.learning_rate, a.boundary_weight)):
        p.error('Learning rate and boundary weight must be finite and positive')
    if not a.source_root.is_dir():
        p.error('Use an existing VisA source directory')
    if not a.source_only and (not a.target_root or not a.target_root.is_dir() or a.target_root == a.source_root):
        p.error('Use a distinct cross-domain target root or pass --source_only')

    manifest = _read(a.source_manifest)
    if manifest.get('source') is not True or not manifest.get('train') or not manifest.get('val'):
        p.error('Expected a source manifest with train and val splits')
    if {row['img_path'] for row in manifest['train']} & {row['img_path'] for row in manifest['val']}:
        p.error('Source train and validation overlap')
    holdout = sorted(set(a.holdout_classes))
    train = _groups(a.source_root, [row for row in manifest['train'] if row['cls_name'] not in holdout])
    val = _groups(a.source_root, manifest['val'], holdout)
    keys = ('seed', 'epochs', 'steps_per_epoch', 'pairs_per_step', 'learning_rate', 'boundary_weight',
            'boundary_radius')
    settings = {key: getattr(a, key) for key in keys}
    base = {'base_checkpoint_sha256': _digest(a.checkpoint), 'device': a.device, 'protocol': 'saf_boundary_v1'}
    training_inputs = {**base, **settings, 'manifest_sha256': _digest(a.source_manifest),
                       'data_root': str(a.source_root), 'holdout_classes': holdout}
    source_out = a.out / 'source'
    source_out.mkdir(parents=True, exist_ok=True)
    outputs = {name: source_out / f'{name}.pth' for name in ('control', 'directional')}
    receipt = source_out / 'training.json'
    if receipt.exists():
        saved = _read(receipt)
        hashes = {name: _digest(path) for name, path in outputs.items()}
        if saved['inputs'] != training_inputs or saved['checkpoint_sha256'] != hashes:
            p.error('Training inputs or output checkpoints changed. Use a new --out directory.')
    else:
        from zero_shot.saf_boundary import fit

        history = fit(a.checkpoint, a.source_root, train, outputs, settings, a.device)
        hashes = {name: _digest(path) for name, path in outputs.items()}
        _write(receipt, {'inputs': training_inputs, 'checkpoint_sha256': hashes, 'losses': history,
                         'training_classes': {cls: len(rows) for cls, rows in train.items()},
                         'validation_classes': {cls: len(rows) for cls, rows in val.items()}})

    signatures = {**base, 'checkpoint_sha256': hashes}
    source_data = {**signatures, 'manifest_sha256': training_inputs['manifest_sha256'],
                   'data_root': str(a.source_root), 'classes': holdout, 'split': 'val'}
    result = _evaluate(source_out / 'results.json', a.checkpoint, outputs, a.source_root, val, source_data, a.device)
    selection = _select(result)
    _write(source_out / 'selection.json', {'inputs': source_data, **selection})
    print(f'VisA selected {selection["selected"]}', flush=True)
    if a.source_only:
        return

    target_out = a.out / 'mvtec'
    target_out.mkdir(parents=True, exist_ok=True)
    report = {'source_selected': selection['selected'], 'evaluated': False}
    if selection['selected'] == 'directional':
        if a.target_manifest is None:
            from zero_shot.manifest import build_target_manifest

            a.target_manifest = target_out / 'target_manifest.json'
            build_target_manifest(a.target_root, a.target_manifest)
        target = _read(a.target_manifest)
        if target.get('source') or not target.get('eval'):
            p.error('Expected a target manifest with an eval split')
        groups = _groups(a.target_root, target['eval'])
        data = {**signatures, 'manifest_sha256': _digest(a.target_manifest),
                'data_root': str(a.target_root), 'split': 'eval'}
        target_run = _evaluate(target_out / 'results.json', a.checkpoint, outputs, a.target_root, groups, data, a.device)
        metrics = target_run['means']
        versus_frozen = _delta(metrics['frozen'], metrics['directional'])
        versus_control = _delta(metrics['control'], metrics['directional'])
        report.update(evaluated=True, inputs=data, means=metrics, directional_minus_frozen_pp=versus_frozen,
                      directional_minus_control_pp=versus_control,
                      passed=_passes_target(versus_frozen) and _passes_target(versus_control),
                      matched_fpr_audit=target_run['directional_vs_control_matched_fpr'])
    else:
        report['source_rejection_reasons'] = selection['rejection_reasons']
    _write(target_out / 'comparison.json', report)
    print(f'Cross-domain report -> {target_out / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
