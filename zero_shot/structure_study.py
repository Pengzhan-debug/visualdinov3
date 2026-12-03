"""Train and select a structural map on VisA before paired cross-domain evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from zero_shot.cross_domain import _evaluate, compare
from zero_shot.gate_sweep import FPRS
from zero_shot.iterate import _checkpoint_pair, _evidence_settings, _pick
from zero_shot.pixel_sweep import IMAGE_WEIGHTS, _assert_fixed_scores, _digest, _read, _write


IMAGE_CANDIDATES = (0.0, 0.10, 0.25, 0.50)
PIXEL_CANDIDATES = (0.0, 0.25, 0.50)
PIXEL_DIAGNOSTIC = {'matched_fpr': FPRS, 'matched_fpr_reference': 'ungated'}


def _select_image_components(result, sample_metrics):
    def mean(rows, metric):
        return sum(row[metric] for row in rows.values()) / len(rows)

    rows = []
    for weight in IMAGE_CANDIDATES:
        real, stress = {}, {}
        for cls, values in result['per_class'].items():
            diag = values['diag']
            edits = values['structure_pairs']
            if not edits:
                raise ValueError(f'No effective held-out structural edits for {cls}')

            def score(components):
                return components['evidence_baseline'] + weight * components['structure_evidence']

            labels = [row['label'] for row in diag]
            scores = [score(row['score_components']) for row in diag]
            positives = [score(row) for row in edits]
            normals = [value for label, value in zip(labels, scores) if not label]
            real[cls] = sample_metrics(labels, scores)
            stress[cls] = {'n_normal': len(normals), 'n_edits': len(edits), **sample_metrics(
                [0] * len(normals) + [1] * len(positives), normals + positives)}
        summary = {'real_auroc': mean(real, 'auroc'), 'real_ap': mean(real, 'ap'),
                   'stress_auroc': mean(stress, 'auroc'), 'stress_ap': mean(stress, 'ap')}
        rows.append({'weight': weight, 'mean': summary, 'real_classes': real, 'stress_classes': stress})

    baseline = rows[0]['mean']
    for row in rows:
        m = row['mean']
        row['qualifies'] = (m['stress_auroc'] > baseline['stress_auroc'] + 1e-12
                            and m['stress_ap'] + 1e-12 >= baseline['stress_ap']
                            and m['real_auroc'] + 1e-12 >= baseline['real_auroc']
                            and m['real_ap'] + 1e-12 >= baseline['real_ap'])
    chosen = max((row for row in rows if row['qualifies']),
                 key=lambda row: (row['mean']['stress_auroc'], row['mean']['stress_ap'], -row['weight']),
                 default=rows[0])
    return chosen['weight'], rows


def _source_selection(out, common, data, structure):
    from zero_shot.metrics import sample_metrics

    base = _evaluate(out / 'baseline', common, {}, data)
    rows = [{'weight': 0.0, 'mean': base['mean']}]
    head = {'structure_ckpt': str(structure)}
    provenance = {**data, 'structure_sha256': _digest(structure)}
    image_weight = 0.0
    image_rows = []
    for weight in PIXEL_CANDIDATES[1:]:
        audit = {'score_ablation': True, 'audit_structure_pairs': True} if weight == PIXEL_CANDIDATES[1] else {}
        options = {**head, **PIXEL_DIAGNOSTIC, 'structure_pixel_weight': weight, **audit}
        candidate = _evaluate(out / f'pixel_{weight:g}', common, options, provenance)
        _assert_fixed_scores(base, candidate)
        rows.append({'weight': weight, 'mean': candidate['mean'],
                     'operating_points': candidate['matched_fpr_audit']['operating_points']})
        if audit:
            image_weight, image_rows = _select_image_components(candidate, sample_metrics)
    pixel_weight = _pick(rows, 0.0, 'weight', 'px_auroc', ('px_ap', 'px_aupro'))
    selection = {'inputs': provenance, 'holdout_classes': common['classes'], 'split': 'val',
                 'image_candidates': image_rows, 'pixel_candidates': rows,
                 'image_weight': image_weight, 'pixel_weight': pixel_weight}
    _write(out / 'selection.json', selection)
    print(f'VisA selected structural weights image={image_weight:g}, pixel={pixel_weight:g}', flush=True)
    return selection


def _target_baseline(path, common, signatures):
    saved = _read(path / 'inputs.json')
    result = _read(path / 'results.json')
    if any(result['config'].get(key) != value for key, value in common.items()):
        raise ValueError('Prior baseline evaluation differs from the requested target setup')
    if any(saved['inputs'].get(key) != value for key, value in signatures.items()):
        raise ValueError('Prior baseline was evaluated with different inputs')
    if (result['config']['split'] != 'eval'
            or any(result['config'].get(key, 0.0) for key in (
                'window_weight', 'pixel_gate_strength', 'structure_pixel_weight', 'structure_image_weight'))
            or result['config'].get('relation_mix', 1.0) != 1.0):
        raise ValueError('Prior target baseline has experimental options enabled')
    return result


def _target_report(out, common, signatures, selection, structure, reuse):
    base = _target_baseline(reuse, common, signatures) if reuse else _evaluate(out / 'baseline', common, {}, signatures)
    iw, pw = selection['image_weight'], selection['pixel_weight']
    report = {'source_image_weight': iw, 'source_pixel_weight': pw, 'baseline': base['mean'],
              'target_inputs': signatures,
              'reused_baseline': str(reuse) if reuse else None, 'variant': None, 'passed': False}
    if iw or pw:
        options = {'structure_ckpt': str(structure), 'structure_image_weight': iw, 'structure_pixel_weight': pw}
        if pw:
            options.update(PIXEL_DIAGNOSTIC)
        candidate = _evaluate(out / 'candidate', common, options, {**signatures, 'structure_sha256': _digest(structure)})
        if not iw:
            _assert_fixed_scores(base, candidate)
        delta = compare(base, candidate, frozen_pixels=not pw)
        keys = ('sample_auroc', 'auroc', 'ap', 'aupro')
        per_class = {cls: {key: 100 * (row[key] - base['per_class'][cls][key]) for key in keys}
                     for cls, row in candidate['per_class'].items()}
        report['variant'] = {'mean': candidate['mean'], 'delta_pp': delta, 'per_class_delta_pp': per_class,
                             'matched_fpr_audit': candidate.get('matched_fpr_audit')}
        report['passed'] = (delta['smp_auroc'] > 0 and delta['px_auroc'] > 0
                            and delta['px_ap'] >= 0 and delta['px_aupro'] >= 0)
    _write(out / 'comparison.json', report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--relation_selection', required=True, type=Path)
    p.add_argument('--source_root', required=True, type=Path)
    p.add_argument('--source_manifest', required=True, type=Path)
    p.add_argument('--source_out', required=True, type=Path)
    p.add_argument('--target_root', type=Path)
    p.add_argument('--target_manifest', type=Path)
    p.add_argument('--target_baseline', type=Path, help='Previous baseline directory with inputs.json and results.json')
    p.add_argument('--out', type=Path)
    p.add_argument('--source_only', action='store_true')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--steps_per_epoch', type=int, default=300)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--layers', type=int, nargs=2, metavar=('EARLY', 'LATE'),
                   help='Two DINO layers for the structural map head (default: last two profile layers)')
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    if a.epochs < 1 or a.steps_per_epoch < 1:
        p.error('Epochs and steps per epoch must be positive')
    if a.layers and a.layers[0] >= a.layers[1]:
        p.error('--layers requires two distinct layers in ascending order')
    if not a.source_root.is_dir():
        p.error('--source_root must be an existing VisA directory')
    if not a.source_only and (not a.target_root or not a.target_root.is_dir() or not a.out
                              or a.target_root == a.source_root or a.out == a.source_out):
        p.error('Cross-domain evaluation needs a distinct --target_root and --out')

    manifest = _read(a.source_manifest)
    if manifest.get('source') is not True or not manifest.get('train') or not manifest.get('val'):
        p.error('Expected a VisA source manifest with train and validation splits')
    if {row['img_path'] for row in manifest['train']} & {row['img_path'] for row in manifest['val']}:
        p.error('Source train and validation overlap')
    manifest_sha = _digest(a.source_manifest)
    paths, hashes, holdout = _checkpoint_pair(a.relation_selection, a.source_manifest, manifest_sha,
                                               roles=('structured',))
    for cls in holdout:
        rows = [row for row in manifest['val'] if row['cls_name'] == cls]
        if {int(row['anomaly']) for row in rows} != {0, 1}:
            p.error(f'Held-out class {cls} needs both validation labels')
        for row in rows:
            if int(row['anomaly']) and (not row.get('mask_path') or not (a.source_root / row['mask_path']).is_file()):
                p.error(f'Held-out abnormal image needs a mask: {row["img_path"]}')
    checkpoint_sha = _digest(a.checkpoint)
    signatures = {'checkpoint_sha256': checkpoint_sha, **hashes}
    data = {**signatures, 'manifest_sha256': manifest_sha}
    settings = {'epochs': a.epochs, 'steps_per_epoch': a.steps_per_epoch, 'seed': a.seed,
                'calibration_per_class': 8, 'patch_ratio': 0.01, 'edit_grids': [4, 6], 'min_edit_pixels': 64}
    if a.layers:
        settings['layers'] = a.layers
    training_inputs = {**data, **settings, 'holdout_classes': holdout, 'device': a.device,
                       'source_root': str(a.source_root), 'protocol': 'structure_map_v1'}
    a.source_out.mkdir(parents=True, exist_ok=True)
    structure = a.source_out / 'structural_map.pth'
    receipt = a.source_out / 'training.json'
    if receipt.exists():
        prior = _read(receipt)
        if prior['inputs'] != training_inputs or prior['structure_sha256'] != _digest(structure):
            p.error('Source training inputs changed. Use a new --source_out.')
    else:
        import torch

        from zero_shot.train_structural_map import fit

        artifact = torch.load(paths['structured'], map_location='cpu')
        profile = _evidence_settings(artifact, checkpoint_sha)
        details = fit(structure, a.source_root, manifest, holdout, profile, a.device, settings)
        _write(receipt, {'inputs': training_inputs, 'structure_sha256': _digest(structure), **details})

    common = {'checkpoint': str(a.checkpoint), 'evidence_ckpt': str(paths['structured']),
              'variant': 'a1', 'propagation': 'replace', 'image_score': 'evidence', **IMAGE_WEIGHTS,
              'pixel_weight': 0.5, 'device': a.device, 'pro_mode': 'visualad', 'map_digest': True}
    selection = _source_selection(a.source_out, {**common, 'target_root': str(a.source_root),
                                  'manifest': str(a.source_manifest), 'split': 'val', 'classes': holdout},
                                  data, structure)
    if a.source_only:
        return

    a.out.mkdir(parents=True, exist_ok=True)
    if a.target_manifest is None:
        from zero_shot.manifest import build_target_manifest

        a.target_manifest = a.out / 'target_manifest.json'
        build_target_manifest(a.target_root, a.target_manifest)
    target = _read(a.target_manifest)
    if target.get('source') or not target.get('eval'):
        p.error('Expected a target manifest with a nonempty eval split')
    for row in target['eval']:
        if int(row['anomaly']) and (not row.get('mask_path') or not (a.target_root / row['mask_path']).is_file()):
            p.error(f'The paired target study needs a mask for {row["img_path"]}')
    _target_report(a.out, {**common, 'target_root': str(a.target_root), 'manifest': str(a.target_manifest)},
                   {**signatures, 'manifest_sha256': _digest(a.target_manifest)}, selection, structure, a.target_baseline)
    print(f'Cross-domain paired results -> {a.out / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
