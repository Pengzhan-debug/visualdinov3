"""Train one SAF candidate on VisA and compare A, C and D inside the full 12+18 model."""

import math

from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.saf_boundary_study import EPSILON, _groups
from zero_shot.saf_full_model_study import _archive, _checks, _evaluate, _parse, _parser, _reference_inputs
from zero_shot.saf_target_diagnostic import OBJECTIVE, _manifest_hash


CANDIDATE = 'full_model_saf'
PAIRS = {'C_minus_A': ('frozen', OBJECTIVE), 'D_minus_A': ('frozen', CANDIDATE), 'D_minus_C': (OBJECTIVE, CANDIDATE)}


def _training_settings(receipt):
    keys = ('seed', 'epochs', 'steps_per_epoch', 'pairs_per_step', 'learning_rate',
            'prototype_margin', 'hard_patches', 'minimum_patch_coverage')
    trained = receipt['inputs']
    half_weight = 0.5 * trained['margin_weight']
    return {**{key: trained[key] for key in keys}, 'patch_margin_weight': half_weight,
            'small_region_weight': half_weight, 'image_margin': 0.25, 'anchor_weight': 0.5,
            'keep_teacher_gap': 0.5, 'region_margin': 0.5, 'background_fraction': 0.01}


def _source_selection(report, archived):
    checks = _checks(report, archived, CANDIDATE, strict_auroc=False)
    means = report['means']
    checks['some_auroc_improved'] = any(means[CANDIDATE][key] > means['frozen'][key] + EPSILON
                                       for key in ('smp_auroc', 'px_auroc'))
    return {'selected': CANDIDATE if all(checks.values()) else 'frozen', 'checks': checks}


def _stats_match(left, right):
    return all(math.isclose(left[key], right[key], rel_tol=1e-5, abs_tol=1e-6) for key in ('mean', 'std'))


def main():
    a = _parse(_parser(__doc__))
    outputs, relation, structure, holdout, signatures, common = _reference_inputs(a)
    source_sha = common['source_manifest_sha256']
    archive_source_dir = a.structure_run / 'source/pixel_0.5'
    archive_source = _archive(archive_source_dir, {**signatures, 'manifest_sha256': source_sha}, 'val', holdout)
    manifest = _read(a.source_manifest)
    train_paths = {row['img_path'] for row in manifest['train']}
    if train_paths.intersection(row['img_path'] for row in manifest['val']):
        raise ValueError('VisA training and validation paths overlap')
    train_groups = _groups(a.source_root, [row for row in manifest['train'] if row['cls_name'] not in holdout])
    source_groups = _groups(a.source_root, manifest['val'], holdout)
    c_training_path = a.saf_run / 'source/training.json'
    c_training = _read(c_training_path)
    train_counts = {key: len(value) for key, value in train_groups.items()}
    if c_training['training_classes'] != train_counts:
        raise ValueError('Training groups differ from the recorded prototype-margin arm')
    settings = _training_settings(c_training)

    import torch

    from zero_shot.saf_full_model import FullModelArms
    from zero_shot.train_saf_full_model import fit

    model = FullModelArms(a.checkpoint, {OBJECTIVE: outputs[OBJECTIVE]}, relation, structure,
                          signatures['checkpoint_sha256'], holdout, a.device)
    reference_normals = model.calibration_entries(manifest)
    normals = [entry for entry in reference_normals if entry['cls_name'] in train_groups]
    if {entry['cls_name'] for entry in normals} != set(train_groups):
        raise ValueError('Expected calibration normals from every SAF training class')
    a_stats = model.z0_statistics(a.source_root, reference_normals, {'frozen': model.arms['frozen']})['frozen']
    a_archived_stats = model.calibration['z0']
    if not _stats_match(a_stats, a_archived_stats):
        raise ValueError(f'Original VisA calibration did not reproduce: {a_stats} vs {a_archived_stats}')

    source = a.out / 'source'
    source.mkdir(parents=True, exist_ok=True)
    calibration_paths = [entry['img_path'] for entry in normals]
    inputs = {'protocol': 'saf_full_model_finetune_v1', **common,
              'training': settings, 'holdout_classes': holdout, 'adapted_calibration_paths': calibration_paths,
              'prototype_margin_training_sha256': _digest(c_training_path)}
    checkpoint = source / f'{CANDIDATE}.pth'
    training_path = source / 'training.json'
    if training_path.exists():
        receipt = _read(training_path)
        if receipt['inputs'] != inputs or receipt['checkpoint_sha256'] != _digest(checkpoint):
            raise ValueError(f'Training inputs or checkpoint changed in {source}; use a new --out directory')
    else:
        history = fit(model, a.checkpoint, checkpoint, a.source_root, train_groups, normals, settings)
        receipt = {'inputs': inputs, 'checkpoint_sha256': _digest(checkpoint), 'training_classes': train_counts,
                   **history}
        _write(training_path, receipt)

    model.arms[CANDIDATE] = model.scorer._load_layer_transforms(torch.load(checkpoint, map_location='cpu'))
    adapted = {name: model.arms[name] for name in (OBJECTIVE, CANDIDATE)}
    stats = model.z0_statistics(a.source_root, normals, adapted)
    if not _stats_match(stats[CANDIDATE], receipt['final_z0']):
        raise ValueError('The saved SAF checkpoint did not reproduce the final training calibration')
    calibration = {'reference_paths': [entry['img_path'] for entry in reference_normals],
                   'adapted_paths': calibration_paths, 'recomputed_reference_z0': a_stats,
                   'used_z0': {'frozen': a_archived_stats, **stats}}
    calibration_path = a.out / 'calibration.json'
    _write(calibration_path, calibration)
    evidence = {**inputs, 'training_sha256': _digest(training_path), 'calibration_sha256': _digest(calibration_path)}
    source_inputs = {**evidence, 'split': 'val', 'archived_results_sha256': _digest(archive_source_dir / 'results.json')}
    report = _evaluate(model, source, a.source_root, source_groups, calibration, source_inputs, archive_source,
                       pairs=PAIRS)
    selection = _source_selection(report, archive_source)
    selection_path = source / 'selection.json'
    _write(selection_path, {'inputs': source_inputs, **selection})
    print(f'VisA selected {selection["selected"]}; details -> {selection_path}', flush=True)
    if a.source_only or selection['selected'] != CANDIDATE:
        return

    target_sha = _manifest_hash(a.target_manifest)
    target_dir = a.structure_run / 'mvtec/candidate'
    archive_target = _archive(target_dir, {**signatures, 'manifest_sha256': target_sha}, 'eval')
    target_groups = _groups(a.target_root, _read(a.target_manifest)['eval'])
    target_inputs = {**evidence, 'split': 'eval', 'target_manifest_sha256': target_sha,
                     'target_root': str(a.target_root.resolve()), 'selection_sha256': _digest(selection_path),
                     'archived_results_sha256': _digest(target_dir / 'results.json')}
    target = _evaluate(model, a.out / 'mvtec', a.target_root, target_groups, calibration, target_inputs, archive_target,
                       target=True, pairs=PAIRS)
    print(f'MVTec D passed the dual-level criteria: {target["meets_target_criteria"][CANDIDATE]["passed"]}', flush=True)


if __name__ == '__main__':
    main()
