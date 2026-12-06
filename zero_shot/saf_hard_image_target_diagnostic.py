"""Evaluate the saved A, D and E models on the archived MVTec split."""

import argparse
from hashlib import sha256
import math
from pathlib import Path

from zero_shot.iterate import _checkpoint_pair
from zero_shot.pixel_sweep import _digest, _read
from zero_shot.saf_boundary_study import _groups
from zero_shot.saf_full_model_finetune import CANDIDATE, HARD_CANDIDATE, HARD_PAIRS, _source_selection, _stats_match
from zero_shot.saf_full_model_study import EXPERIMENT, SETTINGS, _archive, _comparison, _evaluate
from zero_shot.saf_target_diagnostic import REFERENCE_RUN, _manifest_hash


def _matches_text_hash(path, expected):
    data = path.read_bytes()
    return expected in (sha256(data).hexdigest(), sha256(data.replace(b'\r\n', b'\n')).hexdigest())


def _recorded_source(run, training, d_training, archive_dir, archived):
    source = run / 'source'
    results = _read(source / 'results.json')
    selection = _read(source / 'selection.json')
    inputs = results['inputs']
    files = {'training_sha256': source / 'training.json', 'calibration_sha256': run / 'calibration.json',
             'archived_results_sha256': archive_dir / 'results.json'}
    fields = {key: inputs[key] for key in files}
    if (inputs != {**training['inputs'], **fields, 'split': 'val'}
            or any(not _matches_text_hash(path, fields[key]) for key, path in files.items())):
        raise ValueError('E training, calibration and VisA evaluation must come from the same recorded run')
    report = _comparison(results, archived, pairs=HARD_PAIRS)
    if (not report['baseline_reproduction']['passed']
            or selection != {'inputs': inputs, **_source_selection(report, archived, HARD_CANDIDATE)}):
        raise ValueError('The saved VisA evaluation does not reproduce the recorded source selection')

    calibration = _read(run / 'calibration.json')
    stats = calibration['used_z0']
    if (calibration['adapted_paths'] != inputs['adapted_calibration_paths']
            or set(stats) != {'frozen', CANDIDATE, HARD_CANDIDATE}
            or any(not math.isfinite(s['mean']) or not math.isfinite(s['std']) or s['std'] <= 0 for s in stats.values())
            or not _stats_match(stats[CANDIDATE], d_training['final_z0'])
            or not _stats_match(stats[HARD_CANDIDATE], training['final_z0'])):
        raise ValueError('The VisA calibration stats do not match the recorded SAF checkpoints')
    return calibration, selection, fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path, help='Original VisualAD A weights')
    parser.add_argument('--target_root', required=True, type=Path, help='MVTec dataset directory')
    parser.add_argument('--target_manifest', type=Path, default=REFERENCE_RUN / 'target_manifest.json')
    parser.add_argument('--source_manifest', type=Path, default=EXPERIMENT.parent / 'zero_shot/manifests/source.json')
    parser.add_argument('--hard_run', type=Path, default=EXPERIMENT / 'zs_saf_hard_image_pairs')
    parser.add_argument('--full_model_run', type=Path, default=EXPERIMENT / 'zs_saf_full_model_finetune')
    parser.add_argument('--structure_run', type=Path, default=EXPERIMENT / 'zs_structural_map_12_18')
    parser.add_argument('--relation_selection', type=Path, default=EXPERIMENT / 'zs_structured_residual/relation/selection.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', type=Path, help='Defaults to mvtec_exploratory in the E run')
    a = parser.parse_args()
    training = _read(a.hard_run / 'source/training.json')
    inputs = training['inputs']
    target_root = a.target_root.resolve()
    if not target_root.is_dir() or target_root == Path(inputs['source_root']).resolve():
        parser.error('Use the MVTec dataset root, distinct from the recorded VisA root')
    if inputs['protocol'] != 'saf_full_model_hard_pairs_v1' or inputs['settings'] != SETTINGS:
        raise ValueError('Expected a recorded E run with the locked 12+18 model settings')

    d_receipt_path = a.full_model_run / 'source/training.json'
    d_training = _read(d_receipt_path)
    outputs = {CANDIDATE: a.full_model_run / f'source/{CANDIDATE}.pth',
               HARD_CANDIDATE: a.hard_run / f'source/{HARD_CANDIDATE}.pth'}
    weights = {name: _digest(path) for name, path in outputs.items()}
    if (not _matches_text_hash(d_receipt_path, inputs['d_training_sha256'])
            or weights[CANDIDATE] != inputs['d_checkpoint_sha256'] or weights[CANDIDATE] != d_training['checkpoint_sha256']
            or weights[HARD_CANDIDATE] != training['checkpoint_sha256']):
        raise ValueError('Use the exact D and E weights recorded for the VisA comparison')

    source_sha = inputs['source_manifest_sha256']
    if not _matches_text_hash(a.source_manifest, source_sha):
        raise ValueError('Expected the recorded VisA manifest')
    relation, relation_sha, holdout = _checkpoint_pair(a.relation_selection, a.source_manifest,
                                                       _digest(a.source_manifest), roles=('structured',))
    structure = a.structure_run / 'source/structural_map.pth'
    signatures = {'checkpoint_sha256': _digest(a.checkpoint), **relation_sha, 'structure_sha256': _digest(structure)}
    if holdout != inputs['holdout_classes'] or any(inputs[key] != value for key, value in signatures.items()):
        raise ValueError('Expected the same A, frozen heads and VisA holdout as the recorded E run')
    source_dir = a.structure_run / 'source/pixel_0.5'
    source = _archive(source_dir, {**signatures, 'manifest_sha256': source_sha}, 'val', holdout)
    calibration, selection, source_receipts = _recorded_source(a.hard_run, training, d_training, source_dir, source)

    target_sha = _manifest_hash(a.target_manifest)
    archive_dir = a.structure_run / 'mvtec/candidate'
    archived = _archive(archive_dir, {**signatures, 'manifest_sha256': target_sha}, 'eval')
    groups = _groups(target_root, _read(a.target_manifest)['eval'])
    provenance = {'protocol': 'saf_hard_image_target_diagnostic_v1', 'settings': SETTINGS, 'split': 'eval',
                  **signatures, 'saf_checkpoint_sha256': weights, 'visa_receipts': source_receipts,
                  'source_selection_sha256': _digest(a.hard_run / 'source/selection.json'),
                  'archived_results_sha256': _digest(archive_dir / 'results.json'), 'target_manifest_sha256': target_sha,
                  'target_root': str(target_root), 'device': a.device}

    from zero_shot.saf_full_model import FullModelArms

    model = FullModelArms(a.checkpoint, outputs, relation['structured'], structure,
                          signatures['checkpoint_sha256'], holdout, a.device)
    if model.calibration['z0'] != calibration['used_z0']['frozen']:
        raise ValueError('The archived A calibration differs from the recorded E evaluation')
    out = a.out or a.hard_run / 'mvtec_exploratory'
    metadata = {'exploratory': True, 'source_selected': selection['selected'], 'source_checks': selection['checks']}
    _evaluate(model, out, target_root, groups, calibration, provenance, archived,
              target=True, pairs=HARD_PAIRS, report_metadata=metadata)


if __name__ == '__main__':
    main()
