"""Evaluate the recorded SAF prototype-margin arms on the fixed MVTec manifest."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.saf_boundary_study import _delta, _evaluate, _groups, _select, _target_summary


OBJECTIVE = 'prototype_margin'
REFERENCE_RUN = Path(__file__).resolve().parents[1] / 'experiment' / 'zs_structured_residual' / 'mvtec'


def _source_receipt(run_dir, checkpoint):
    source = run_dir / 'source'
    outputs = {name: source / f'{name}.pth' for name in ('control', OBJECTIVE)}
    training_path = source / 'training.json'
    selection_path = source / 'selection.json'
    results_path = source / 'results.json'
    for path in (checkpoint, training_path, selection_path, results_path, *outputs.values()):
        if not path.is_file():
            raise FileNotFoundError(f'Expected an existing VisA experiment input: {path}')
    training = _read(training_path)
    selection = _read(selection_path)
    results = _read(results_path)

    base_hash = _digest(checkpoint)
    weights = {name: _digest(path) for name, path in outputs.items()}
    inputs = training['inputs']
    if (inputs['protocol'] != 'saf_prototype_margin_v1' or inputs['base_checkpoint_sha256'] != base_hash
            or training['checkpoint_sha256'] != weights):
        raise ValueError('The supplied checkpoints do not match the recorded VisA prototype-margin training')
    expected = {
        **{key: inputs[key] for key in ('base_checkpoint_sha256', 'device', 'protocol', 'manifest_sha256', 'data_root')},
        'checkpoint_sha256': weights, 'classes': inputs['holdout_classes'], 'split': 'val',
    }
    if results['inputs'] != expected or selection != {'inputs': expected, **_select(results, OBJECTIVE)}:
        raise ValueError('The training receipt, VisA results and selection do not form one recorded run')

    signatures = {'base_checkpoint_sha256': base_hash, 'checkpoint_sha256': weights,
                  'source_selection_sha256': _digest(selection_path)}
    return outputs, selection, signatures, Path(inputs['data_root'])


def _manifest_hash(path):
    expected = _read(REFERENCE_RUN / 'structured' / 'inputs.json')['inputs']['manifest_sha256']
    contents = path.read_bytes()
    actual = sha256(contents).hexdigest()
    # Windows Git checkouts can translate newlines in the archived manifest.
    if actual != expected and sha256(contents.replace(b'\r\n', b'\n')).hexdigest() != expected:
        raise ValueError('Expected the same MVTec test manifest as the recorded cross-domain experiments')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path, help='Original VisualAD checkpoint')
    parser.add_argument('--run_dir', required=True, type=Path, help='Completed prototype-margin study directory')
    parser.add_argument('--target_root', required=True, type=Path, help='MVTec dataset directory')
    parser.add_argument('--target_manifest', type=Path, default=REFERENCE_RUN / 'target_manifest.json')
    parser.add_argument('--device', default='cuda:0')
    a = parser.parse_args()
    checkpoint = a.checkpoint.resolve()
    run_dir = a.run_dir.resolve()
    target_root = a.target_root.resolve()
    outputs, selection, signatures, source_root = _source_receipt(run_dir, checkpoint)
    if not target_root.is_dir() or target_root == source_root.resolve():
        parser.error('Use the MVTec dataset root, distinct from the VisA training root')
    manifest_sha = _manifest_hash(a.target_manifest)
    target = _read(a.target_manifest)
    if target.get('source') or not target.get('eval'):
        parser.error('Expected a target manifest with an eval split')
    groups = _groups(target_root, target['eval'])
    out = run_dir / 'mvtec_exploratory'
    out.mkdir(parents=True, exist_ok=True)
    data = {**signatures, 'data_root': str(target_root), 'manifest_sha256': manifest_sha,
            'split': 'eval', 'device': a.device, 'protocol': 'saf_prototype_margin_exploratory_v1'}
    result = _evaluate(out / 'results.json', checkpoint, outputs, target_root, groups, data, a.device, OBJECTIVE)
    per_class = {cls: {f'{OBJECTIVE}_minus_{ref}_pp': _delta(row['metrics'][ref], row['metrics'][OBJECTIVE])
                       for ref in ('frozen', 'control')}
                 for cls, row in result['per_class'].items()}
    report = {'exploratory': True, 'source_selected': selection['selected'],
              'source_rejection_reasons': selection['rejection_reasons'],
              **_target_summary(result, OBJECTIVE), 'per_class_delta_pp': per_class}
    _write(out / 'comparison.json', report)
    print(f'Exploratory MVTec report -> {out / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
