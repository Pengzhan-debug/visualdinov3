"""Compare the recorded SAF weights inside the deployed 12+18 cross-domain model."""

from __future__ import annotations

import argparse
from hashlib import sha256
import math
from pathlib import Path, PurePosixPath

from zero_shot.iterate import _checkpoint_pair
from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.saf_boundary_study import EPSILON, _delta, _groups
from zero_shot.saf_target_diagnostic import OBJECTIVE, REFERENCE_RUN, _manifest_hash, _source_receipt


EXPERIMENT = REFERENCE_RUN.parents[1]
SETTINGS = {
    'variant': 'a1', 'propagation': 'replace', 'alpha': 0.3, 'topk': 8, 'window': 5, 'dino_layer': -1,
    'z0_mode': 'sum', 'topk_ratio': 0.01, 'image_score': 'evidence', 'patch_weight': 0.25, 'relation_weight': 0.25,
    'pixel_weight': 0.5, 'structure_image_weight': 0.0, 'structure_pixel_weight': 0.5, 'window_weight': 0.0,
    'pixel_gate_strength': 0.0, 'alternate_evidence_ckpt': None, 'visualad_baseline': False,
    'restored_ln_post': True, 'image_size': 518, 'limit_per_class': 0, 'shuffle_check': False, 'pro_mode': 'visualad',
}
METRIC_TOL = 1e-5


def _archive(path, signatures, split, classes=None):
    result = _read(path / 'results.json')
    config = result['config']
    expected = {**SETTINGS, 'split': split, 'classes': classes}
    if _read(path / 'inputs.json')['inputs'] != signatures or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Expected the exact deployed 12+18 model and manifest in {path}')
    return result


def _point(audit):
    return next(row for row in audit['operating_points'] if row['requested_fpr'] == 0.01)


def _reproduction(result, archived):
    original_root = PurePosixPath(archived['config']['target_root'].replace('\\', '/'))
    replayed, original = result['per_class'], archived['per_class']
    classes_match = set(replayed) == set(original)

    def matches(first, second):
        return math.isclose(first, second, rel_tol=0, abs_tol=METRIC_TOL)

    macro_matches = all(matches(result['means']['frozen'][metric], value) for metric, value in archived['mean'].items())
    per_class = {}
    for cls in sorted(replayed.keys() & original.keys()):
        before, after = original[cls], replayed[cls]
        rows = {PurePosixPath(row['path'].replace('\\', '/')).relative_to(original_root).as_posix(): row
                for row in before['diag']}
        current = {row['path'].replace('\\', '/'): row for row in after['diag']}
        paths_match = rows.keys() == current.keys() and len(current) == before['n']
        errors = [abs(current[path]['scores']['frozen'] - rows[path]['score']) for path in rows.keys() & current.keys()]
        scores_match = paths_match and all(row['label'] == current[path]['label'] and math.isclose(
            row['score'], current[path]['scores']['frozen'], rel_tol=1e-6, abs_tol=1e-5) for path, row in rows.items())
        per_class[cls] = {
            'paths_match': paths_match, 'scores_match': scores_match, 'max_abs_score_error': max(errors, default=None),
            'metrics_match': all(matches(value, before[key.removeprefix('px_').replace('smp_', 'sample_', 1)])
                                 for key, value in after['metrics']['frozen'].items()),
            'map_bytes_match': before['map_sha256'] == after['frozen_map_sha256'],
        }
    old_counts = _point(archived['matched_fpr_audit'])['counts']
    original_small = (old_counts['small_regions'], old_counts['small_detected'])
    small_regions_match = all(original_small == (new['small_regions'], new['small_baseline_detected'])
                              for new in (_point(audit)['counts'] for audit in result['matched_fpr_vs_frozen'].values()))
    passed = classes_match and macro_matches and small_regions_match and all(
        row['paths_match'] and row['scores_match'] and row['metrics_match'] for row in per_class.values())
    return {'passed': passed, 'classes_match': classes_match, 'macro_metrics_match': macro_matches,
            'small_regions_match_at_1pct_fpr': small_regions_match, 'archived_mean': archived['mean'],
            'archived_small_regions': {'detected': old_counts['small_detected'], 'total': old_counts['small_regions']},
            'metric_abs_tol': METRIC_TOL, 'per_class': per_class}


def _checks(result, archived, name, *, strict_auroc):
    point = _point(result['matched_fpr_vs_frozen'][name])
    candidate, reference = result['means'][name], result['means']['frozen']
    checks = {}
    for key in ('smp_auroc', 'px_auroc', 'px_ap', 'px_aupro'):
        baseline = max(reference[key], archived['mean'][key])
        if strict_auroc and key.endswith('_auroc'):
            checks[key] = candidate[key] > baseline + EPSILON
        else:
            checks[key] = candidate[key] >= baseline - EPSILON
    checks['matched_background_fpr'] = abs(point['background_fpr'] - point['reference_background_fpr']) <= 0.001
    counts = point['counts']
    checks['small_region_recall'] = counts['small_detected'] >= counts['small_baseline_detected']
    return checks


def _comparison(result, archived, *, target=False, pairs=None):
    means = result['means']
    if pairs is None:
        pairs = {'B_minus_A': ('frozen', 'control'), 'C_minus_A': ('frozen', OBJECTIVE),
                 'C_minus_B': ('control', OBJECTIVE)}
    report = {
        'baseline_reproduction': _reproduction(result, archived), 'means': means,
        'delta_pp': {key: _delta(means[ref], means[arm]) for key, (ref, arm) in pairs.items()},
        'per_class_delta_pp': {cls: {key: _delta(row['metrics'][ref], row['metrics'][arm])
                                    for key, (ref, arm) in pairs.items()} for cls, row in result['per_class'].items()},
        'matched_fpr_vs_frozen': result['matched_fpr_vs_frozen'],
    }
    if not target or not report['baseline_reproduction']['passed']:
        return report
    report['meets_target_criteria'] = {}
    for name in result['matched_fpr_vs_frozen']:
        checks = _checks(result, archived, name, strict_auroc=True)
        report['meets_target_criteria'][name] = {'passed': all(checks.values()), 'checks': checks}
    return report


def _evaluate(model, directory, root, groups, calibration, inputs, archived, *, target=False, pairs=None,
              report_metadata=None):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'results.json'
    if path.exists():
        result = _read(path)
        if result['inputs'] != inputs:
            raise ValueError(f'Inputs changed for {path}; use a new --out directory')
    else:
        result = model.evaluate(root, groups, directory, calibration['used_z0'])
        result['inputs'] = inputs
        _write(path, result)
    report = {**(report_metadata or {}), **_comparison(result, archived, target=target, pairs=pairs)}
    _write(directory / 'comparison.json', report)
    if not report['baseline_reproduction']['passed']:
        raise ValueError(f'A did not reproduce the archived full model; see {directory / "comparison.json"}')
    print(f'A reproduced the archived full model; report -> {directory / "comparison.json"}', flush=True)
    return report


def _parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--source_root', required=True, type=Path)
    parser.add_argument('--source_manifest', type=Path, default=EXPERIMENT.parent / 'zero_shot/manifests/source.json')
    parser.add_argument('--target_root', type=Path)
    parser.add_argument('--target_manifest', type=Path, default=REFERENCE_RUN / 'target_manifest.json')
    parser.add_argument('--saf_run', type=Path, default=EXPERIMENT / 'zs_saf_prototype_margin')
    parser.add_argument('--structure_run', type=Path, default=EXPERIMENT / 'zs_structural_map_12_18')
    parser.add_argument('--relation_selection', type=Path, default=EXPERIMENT / 'zs_structured_residual/relation/selection.json')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--source_only', action='store_true')
    return parser


def _parse(parser):
    a = parser.parse_args()
    if not a.source_root.is_dir() or (not a.source_only and (
            not a.target_root or not a.target_root.is_dir() or a.target_root.resolve() == a.source_root.resolve())):
        parser.error('Use a VisA source root and a separate MVTec target root, or pass --source_only')
    return a


def _reference_inputs(a):
    outputs, selection, saf, _ = _source_receipt(a.saf_run, a.checkpoint)
    manifest_sha = selection['inputs']['manifest_sha256']
    manifest_data = a.source_manifest.read_bytes()
    if manifest_sha not in {sha256(manifest_data).hexdigest(), sha256(manifest_data.replace(b'\r\n', b'\n')).hexdigest()}:
        raise ValueError('Expected the same VisA manifest used to train the SAF arms')
    paths, relation_sha, holdout = _checkpoint_pair(a.relation_selection, a.source_manifest, _digest(a.source_manifest),
                                                    roles=('structured',))
    if set(holdout) != set(selection['inputs']['classes']):
        raise ValueError('The SAF and the structured evidence runs must share the VisA holdout')
    structure_path = a.structure_run / 'source/structural_map.pth'
    structure_sha = _digest(structure_path)
    signatures = {'checkpoint_sha256': saf['base_checkpoint_sha256'], **relation_sha, 'structure_sha256': structure_sha}
    common = {'settings': SETTINGS, 'device': a.device, 'source_root': str(a.source_root.resolve()),
              'source_manifest_sha256': manifest_sha, 'saf': saf, **signatures}
    return outputs, paths['structured'], structure_path, holdout, signatures, common


def main():
    a = _parse(_parser(__doc__))
    outputs, relation_path, structure_path, holdout, signatures, common = _reference_inputs(a)
    manifest_sha = common['source_manifest_sha256']
    source_path = a.structure_run / 'source/pixel_0.5'
    archived_source = _archive(source_path, {**signatures, 'manifest_sha256': manifest_sha}, 'val', holdout)
    manifest = _read(a.source_manifest)
    source_groups = _groups(a.source_root, manifest['val'], holdout)

    from zero_shot.saf_full_model import FullModelArms

    a.out.mkdir(parents=True, exist_ok=True)
    model = FullModelArms(a.checkpoint, outputs, relation_path, structure_path,
                          signatures['checkpoint_sha256'], holdout, a.device)
    inputs = {'protocol': 'saf_full_model_v1', **common}
    calibration = model.calibrate(a.source_root, manifest)
    calibration_path = a.out / 'calibration.json'
    _write(calibration_path, {'inputs': inputs, **calibration})
    if not calibration['frozen_calibration_reproduced']:
        raise ValueError(f'The original Z0 VisA calibration was not reproduced; see {calibration_path}')
    inputs['calibration_sha256'] = _digest(calibration_path)
    source_inputs = {**inputs, 'archived_results_sha256': _digest(source_path / 'results.json'), 'split': 'val'}
    _evaluate(model, a.out / 'source', a.source_root, source_groups, calibration, source_inputs, archived_source)
    if not a.source_only:
        target_sha = _manifest_hash(a.target_manifest)
        target_path = a.structure_run / 'mvtec/candidate'
        archived_target = _archive(target_path, {**signatures, 'manifest_sha256': target_sha}, 'eval')
        target_groups = _groups(a.target_root, _read(a.target_manifest)['eval'])
        target_inputs = {**inputs, 'archived_results_sha256': _digest(target_path / 'results.json'), 'split': 'eval',
                         'target_manifest_sha256': target_sha, 'target_root': str(a.target_root.resolve())}
        _evaluate(model, a.out / 'mvtec', a.target_root, target_groups, calibration, target_inputs, archived_target,
                  target=True)


if __name__ == '__main__':
    main()
