"""Train the shared 12+18 evidence head on VisA and directly compare A/F on MVTec."""

import argparse
from pathlib import Path

from zero_shot.iterate import _checkpoint_pair
from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.saf_boundary_study import _groups
from zero_shot.saf_full_model_study import EXPERIMENT, SETTINGS, _archive, _evaluate
from zero_shot.saf_target_diagnostic import REFERENCE_RUN, _manifest_hash


TRAINING = {
    'layers': [12, 18], 'seed': 42, 'epochs': 3, 'steps_per_epoch': 150, 'pairs_per_step': 2,
    'learning_rate': 1e-4, 'image_margin': 0.25, 'keep_teacher_gap': 0.5, 'anchor_weight': 0.5,
    'region_margin': 0.5, 'background_fraction': 0.01, 'region_weight': 0.25,
    'edit_grids': [4, 6], 'min_edit_pixels': 64, 'edit_weight': 0.5,
    'photometric_span': 0.1, 'background_weight': 0.1,
}


def _parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--checkpoint', required=True, type=Path, help='Original VisualAD A weights')
    parser.add_argument('--source_root', required=True, type=Path, help='VisA source training data')
    parser.add_argument('--target_root', required=True, type=Path, help='MVTec test data')
    parser.add_argument('--source_manifest', type=Path, default=EXPERIMENT.parent / 'zero_shot/manifests/source.json')
    parser.add_argument('--target_manifest', type=Path, default=REFERENCE_RUN / 'target_manifest.json')
    parser.add_argument('--structure_run', type=Path, default=EXPERIMENT / 'zs_structural_map_12_18')
    parser.add_argument('--relation_selection', type=Path, default=EXPERIMENT / 'zs_structured_residual/relation/selection.json')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    return parser


def _reference(args, parser):
    args.source_root, args.target_root = args.source_root.resolve(), args.target_root.resolve()
    if not args.source_root.is_dir() or not args.target_root.is_dir() or args.source_root == args.target_root:
        parser.error('Use existing, distinct VisA and MVTec dataset roots')

    relations, relation_hash, holdout = _checkpoint_pair(args.relation_selection, args.source_manifest,
                                                        _digest(args.source_manifest), roles=('structured',))
    source_record = _read(args.relation_selection)
    structure = args.structure_run / 'source/structural_map.pth'
    signatures = {'checkpoint_sha256': _digest(args.checkpoint), **relation_hash, 'structure_sha256': _digest(structure)}
    archive_dir = args.structure_run / 'mvtec/candidate'
    target_sha = _manifest_hash(args.target_manifest)
    archived = _archive(archive_dir, {**signatures, 'manifest_sha256': target_sha}, 'eval')
    manifest = _read(args.source_manifest)
    train_groups = _groups(args.source_root, manifest['train'], source_record['training_classes'])
    model_args = (args.checkpoint, relations['structured'], structure, signatures['checkpoint_sha256'], holdout, args.device)
    inputs = {'settings': SETTINGS, 'source_root': str(args.source_root), 'device': args.device,
              'source_manifest_sha256': source_record['source_manifest_sha256'], **signatures}
    target_inputs = {'split': 'eval', 'target_root': str(args.target_root), 'target_manifest_sha256': target_sha,
                     'archived_results_sha256': _digest(archive_dir / 'results.json')}
    return model_args, inputs, target_inputs, archived, train_groups


def main():
    parser = _parser(__doc__)
    args = parser.parse_args()
    model_args, inputs, target_inputs, archived, train_groups = _reference(args, parser)

    import torch

    from zero_shot.shared_evidence import CANDIDATE, SharedEvidenceModel
    from zero_shot.train_shared_evidence import fit

    model = SharedEvidenceModel(*model_args)
    calibration = {**model.calibration, 'structure_pixel': model.structure_stats['pixel']}
    inputs = {**inputs, 'protocol': 'shared_evidence_12_18_v1', 'training': TRAINING, 'calibration': calibration}
    source_dir = args.out / 'source'
    source_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = source_dir / f'{CANDIDATE}.pth'
    training_path = source_dir / 'training.json'
    if training_path.exists():
        receipt = _read(training_path)
        if receipt['inputs'] != inputs or receipt['checkpoint_sha256'] != _digest(checkpoint):
            raise ValueError(f'Shared head inputs or checkpoint changed in {source_dir}; use another --out directory')
        model.head.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    else:
        history = fit(model, args.source_root, train_groups, TRAINING)
        temp = checkpoint.with_suffix('.tmp')
        torch.save({name: value.detach().cpu() for name, value in model.head.state_dict().items()}, temp)
        temp.replace(checkpoint)
        receipt = {'inputs': inputs, 'checkpoint_sha256': _digest(checkpoint), **history,
                   'training_classes': {cls: len(entries) for cls, entries in train_groups.items()},
                   'shared_projection_channels': model.head.projections[0].out_channels}
        _write(training_path, receipt)

    model.head.eval()
    target_groups = _groups(args.target_root, _read(args.target_manifest)['eval'])
    target_inputs = {**inputs, **target_inputs, 'shared_head_sha256': receipt['checkpoint_sha256']}
    report = _evaluate(model, args.out / 'mvtec', args.target_root, target_groups,
                       {'used_z0': {'frozen': calibration['z0']}}, target_inputs, archived,
                       target=True, pairs={'F_minus_A': ('frozen', CANDIDATE)},
                       report_metadata={'shared_z0': True, 'calibration': 'archived_a'})
    print(f'MVTec shared head passed: {report["meets_target_criteria"][CANDIDATE]["passed"]}', flush=True)


if __name__ == '__main__':
    main()
