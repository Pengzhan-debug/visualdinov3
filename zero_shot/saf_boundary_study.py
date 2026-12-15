"""Run a paired, training-only SAF experiment on VisA and MVTec."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from zero_shot.pixel_sweep import _digest, _read, _write


GUARDRAILS = ('smp_auroc', 'smp_ap', 'px_auroc', 'px_ap', 'px_aupro')
EPSILON = 1e-10


def _groups(root, entries, classes=None, *, require_masks=True):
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
        needs_mask = require_masks and int(item['anomaly'])
        if needs_mask and (not item.get('mask_path') or not (root / item['mask_path']).is_file()):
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


def _select(result, objective='directional'):
    means = result['means']
    candidate = means[objective]
    audit_key = f'{objective}_vs_control_matched_fpr'
    failures = [
        f'{key} fell relative to {name}'
        for name in ('frozen', 'control')
        for key in GUARDRAILS
        if candidate[key] < means[name][key] - EPSILON
    ]
    point = result[audit_key]['operating_points'][0]
    if abs(point['background_fpr'] - point['reference_background_fpr']) > 0.001:
        failures.append('The reference and candidate did not match the background FPR')
    if objective == 'directional':
        for metric in ('boundary_f1', 'boundary_background_fpr'):
            before, after = point['baseline_' + metric], point['candidate_' + metric]
            improves = (before is not None and after is not None and
                        (after > before + EPSILON if metric == 'boundary_f1' else after <= before + EPSILON))
            if not improves:
                failures.append(f'{metric} did not meet the 1% FPR criterion')
    elif not any(candidate[key] > max(means['frozen'][key], means['control'][key]) + EPSILON
                 for key in ('smp_auroc', 'px_auroc')):
        failures.append('Expected an image or pixel AUROC gain over both controls')
    before, after = point['reference_small_region_recall'], point['small_region_recall']
    if before is None or after is None or after < before - EPSILON:
        failures.append('Small-defect recall fell or was unavailable at 1% FPR')
    return {'selected': objective if not failures else 'frozen',
            'rejection_reasons': failures, 'means': means,
            f'{objective}_minus_frozen_pp': _delta(means['frozen'], candidate),
            f'{objective}_minus_control_pp': _delta(means['control'], candidate),
            audit_key: result[audit_key]}


def _evaluate(path, checkpoint, outputs, data_root, groups, signatures, device, objective):
    if path.exists():
        saved = _read(path)
        if saved['inputs'] != signatures:
            raise ValueError(f'Evaluation inputs changed for {path}. Use a new output directory.')
        return saved

    from zero_shot.saf_boundary import evaluate

    result = evaluate(checkpoint, outputs, data_root, groups, path.parent, device, objective=objective)
    result['inputs'] = signatures
    _write(path, result)
    return result


def _passes_target(delta):
    return (delta['smp_auroc'] > EPSILON and delta['px_auroc'] > EPSILON
            and delta['px_ap'] >= -EPSILON and delta['px_aupro'] >= -EPSILON)


def _target_summary(result, objective):
    means = result['means']
    versus_frozen = _delta(means['frozen'], means[objective])
    versus_control = _delta(means['control'], means[objective])
    return {
        'evaluated': True,
        'inputs': result['inputs'],
        'means': means,
        'passed': _passes_target(versus_frozen) and _passes_target(versus_control),
        'matched_fpr_audit': result[f'{objective}_vs_control_matched_fpr'],
        f'{objective}_minus_frozen_pp': versus_frozen,
        f'{objective}_minus_control_pp': versus_control,
    }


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
    p.add_argument('--objective', choices=('directional', 'prototype_margin'), default='directional')
    p.add_argument('--source_only', action='store_true', help='Train and choose on VisA without opening the target')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--steps_per_epoch', type=int, default=150)
    p.add_argument('--pairs_per_step', type=int, default=2)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--boundary_weight', type=float, default=0.5)
    p.add_argument('--boundary_radius', type=int, default=7)
    p.add_argument('--margin_weight', type=float, default=0.5)
    p.add_argument('--prototype_margin', type=float, default=0.20)
    p.add_argument('--hard_patches', type=int, default=8)
    p.add_argument('--minimum_patch_coverage', type=float, default=0.10)
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    if min(a.epochs, a.steps_per_epoch, a.pairs_per_step) < 1 or not math.isfinite(a.learning_rate) or a.learning_rate <= 0:
        p.error('Epochs, steps, pairs and learning rate must be positive')
    if a.objective == 'prototype_margin':
        if a.hard_patches < 1 or not 0 < a.prototype_margin <= 4 or not 0 < a.minimum_patch_coverage <= 1:
            p.error('Require positive hard patch count, margin in (0, 4] and patch coverage in (0, 1]')
        if not math.isfinite(a.margin_weight) or a.margin_weight <= 0:
            p.error('Margin weight must be finite and positive')
        objective_keys = ('margin_weight', 'prototype_margin', 'hard_patches', 'minimum_patch_coverage')
        protocol = 'saf_prototype_margin_v1'
    else:
        if a.boundary_radius < 1 or not math.isfinite(a.boundary_weight) or a.boundary_weight <= 0:
            p.error('Require positive boundary radius and finite positive weight')
        objective_keys = ('boundary_weight', 'boundary_radius')
        protocol = 'saf_boundary_v1'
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
    keys = ('seed', 'epochs', 'steps_per_epoch', 'pairs_per_step', 'learning_rate', *objective_keys)
    settings = {key: getattr(a, key) for key in keys}
    base = {'base_checkpoint_sha256': _digest(a.checkpoint), 'device': a.device, 'protocol': protocol}
    training_inputs = {**base, **settings, 'manifest_sha256': _digest(a.source_manifest),
                       'data_root': str(a.source_root), 'holdout_classes': holdout}
    source_out = a.out / 'source'
    source_out.mkdir(parents=True, exist_ok=True)
    outputs = {name: source_out / f'{name}.pth' for name in ('control', a.objective)}
    receipt = source_out / 'training.json'
    if receipt.exists():
        saved = _read(receipt)
        hashes = {name: _digest(path) for name, path in outputs.items()}
        if saved['inputs'] != training_inputs or saved['checkpoint_sha256'] != hashes:
            p.error('Training inputs or output checkpoints changed. Use a new --out directory.')
    else:
        from zero_shot.saf_boundary import fit

        history = fit(a.checkpoint, a.source_root, train, outputs, settings, a.device, objective=a.objective)
        hashes = {name: _digest(path) for name, path in outputs.items()}
        _write(receipt, {'inputs': training_inputs, 'checkpoint_sha256': hashes, 'losses': history,
                         'training_classes': {cls: len(rows) for cls, rows in train.items()},
                         'validation_classes': {cls: len(rows) for cls, rows in val.items()}})

    signatures = {**base, 'checkpoint_sha256': hashes}
    source_data = {**signatures, 'manifest_sha256': training_inputs['manifest_sha256'],
                   'data_root': str(a.source_root), 'classes': holdout, 'split': 'val'}
    result = _evaluate(source_out / 'results.json', a.checkpoint, outputs, a.source_root, val, source_data,
                       a.device, a.objective)
    selection = _select(result, a.objective)
    _write(source_out / 'selection.json', {'inputs': source_data, **selection})
    print(f'VisA selected {selection["selected"]}', flush=True)
    if a.source_only:
        return

    target_out = a.out / 'mvtec'
    target_out.mkdir(parents=True, exist_ok=True)
    report = {'source_selected': selection['selected'], 'evaluated': False}
    if selection['selected'] == a.objective:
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
        target_run = _evaluate(target_out / 'results.json', a.checkpoint, outputs, a.target_root, groups, data,
                               a.device, a.objective)
        report.update(_target_summary(target_run, a.objective))
    else:
        report['source_rejection_reasons'] = selection['rejection_reasons']
    _write(target_out / 'comparison.json', report)
    print(f'Cross-domain report -> {target_out / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
