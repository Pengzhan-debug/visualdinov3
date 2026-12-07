"""Train the image-only region projection on VisA and directly compare F/G on MVTec."""

from pathlib import Path

from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.saf_boundary_study import EPSILON, _delta, _groups
from zero_shot.saf_full_model_study import EXPERIMENT
from zero_shot.shared_evidence_study import TRAINING as F_TRAINING, _parser, _reference
from zero_shot.shared_layer_study import _recorded_f, _reproduce_f


TRAINING = {key: F_TRAINING[key] for key in ('seed', 'epochs', 'steps_per_epoch', 'learning_rate', 'image_margin',
                                             'keep_teacher_gap', 'anchor_weight')}
TRAINING.update(pairs_per_step=2, pool_per_label=24, hard_count=8)


def _comparison(result, recorded, candidate):
    reference, improved = result['means']['frozen'], result['means'][candidate]
    hashes = {cls: {'shared_head': row['map_sha256']['frozen'], candidate: row['map_sha256'][candidate]}
              for cls, row in result['per_class'].items()}
    reproduction = _reproduce_f(result, recorded)
    equal_maps = all(row['shared_head'] == row[candidate] for row in hashes.values())
    report = {'reference_model': 'shared_head', 'baseline_reproduction': reproduction,
              'pixel_maps_identical': equal_maps, 'pixel_map_sha256': hashes,
              'means': {'shared_head': reference, candidate: improved}, 'delta_pp_vs_f': _delta(reference, improved),
              'per_class_delta_pp_vs_f': {cls: _delta(row['metrics']['frozen'], row['metrics'][candidate])
                                          for cls, row in result['per_class'].items()},
              'matched_fpr_vs_f': result['matched_fpr_vs_frozen']}
    if reproduction['passed']:
        baseline = max(reference['smp_auroc'], recorded['means']['shared_head']['smp_auroc'])
        checks = {'smp_auroc': improved['smp_auroc'] > baseline + EPSILON, 'pixel_maps_identical': equal_maps}
        report['meets_target_criteria_vs_f'] = {'checks': checks, 'passed': all(checks.values())}
    return report


def main():
    parser = _parser(__doc__)
    parser.add_argument('--f_run', type=Path, default=EXPERIMENT / 'zs_shared_evidence_12_18',
                        help='Recorded F run with shared head weights and MVTec results')
    args = parser.parse_args()
    model_args, inputs, target, _, groups = _reference(args, parser)
    train_counts = {cls: len(entries) for cls, entries in groups.items()}
    f_checkpoint, f_sha, f_results, f_results_sha = _recorded_f(args, inputs, target, train_counts)

    import torch

    from zero_shot.region_relation import CANDIDATE, RegionRelationModel
    from zero_shot.train_region_relation import fit

    model = RegionRelationModel(*model_args, f_checkpoint)
    calibration = {**model.calibration, 'structure_pixel': model.structure_stats['pixel']}
    if calibration != f_results['inputs']['calibration']:
        raise ValueError('Expected the archived F calibration')
    inputs = {**inputs, 'protocol': 'region_relation_evidence_v1', 'training': TRAINING,
              'f_checkpoint_sha256': f_sha, 'calibration': calibration,
              'region_clues': ['local_peak', 'positive_structure_coverage', 'z0_peak']}
    source = args.out / 'source'
    source.mkdir(parents=True, exist_ok=True)
    training_path = source / 'training.json'
    weights = source / f'{CANDIDATE}.pth'
    if training_path.exists():
        receipt = _read(training_path)
        if receipt['inputs'] != inputs or receipt['checkpoint_sha256'] != _digest(weights):
            raise ValueError(f'Projection inputs or weights changed in {source}; choose another --out directory')
        model.clue_projection.load_state_dict(torch.load(weights, map_location='cpu'))
    else:
        history = fit(model, args.source_root, groups, TRAINING)
        temp = weights.with_suffix('.tmp')
        torch.save({name: t.detach().cpu() for name, t in model.clue_projection.state_dict().items()}, temp)
        temp.replace(weights)
        receipt = {'inputs': inputs, 'checkpoint_sha256': _digest(weights), **history, 'training_classes': train_counts}
        _write(training_path, receipt)

    model.clue_projection.eval()
    directory = args.out / 'mvtec'
    directory.mkdir(parents=True, exist_ok=True)
    results_path = directory / 'results.json'
    target_inputs = {**inputs, **target, 'f_results_sha256': f_results_sha, 'reference_model': 'shared_head',
                     'region_projection_sha256': receipt['checkpoint_sha256']}
    if results_path.exists():
        results = _read(results_path)
        if results['inputs'] != target_inputs:
            raise ValueError(f'MVTec inputs changed in {directory}; choose another --out directory')
    else:
        target_groups = _groups(args.target_root, _read(args.target_manifest)['eval'])
        results = model.evaluate(args.target_root, target_groups, directory, {})
        results['inputs'] = target_inputs
        _write(results_path, results)
    report = _comparison(results, f_results, CANDIDATE)
    path = directory / 'comparison.json'
    _write(path, report)
    if not report['baseline_reproduction']['passed'] or not report['pixel_maps_identical']:
        raise ValueError(f'F reproduction or F/G pixel heatmap check failed; see {path}')
    print(f'F reproduced on MVTec and F/G heatmaps match; report -> {path}', flush=True)


if __name__ == '__main__':
    main()
