"""Train separate layer-6 and layer-24 additions to F and compare them on MVTec."""

import math
from pathlib import Path

from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.saf_boundary_study import _delta, _groups
from zero_shot.saf_full_model_study import EXPERIMENT, METRIC_TOL, _checks, _point
from zero_shot.saf_hard_image_target_diagnostic import _matches_text_hash
from zero_shot.shared_evidence_study import TRAINING, _parser, _reference


def _recorded_f(args, inputs, target, train_counts):
    run = args.f_run
    training = _read(run / 'source/training.json')
    checkpoint = run / 'source/shared_head.pth'
    recorded = training['inputs']
    checkpoint_sha = _digest(checkpoint)
    if (recorded['protocol'] != 'shared_evidence_12_18_v1' or recorded['training'] != TRAINING
            or any(recorded[key] != value for key, value in inputs.items() if key not in ('source_root', 'device'))
            or training['training_classes'] != train_counts or training['checkpoint_sha256'] != checkpoint_sha):
        raise ValueError('Expected the exact F checkpoint and source data from the recorded 12+18 experiment')
    results_path = run / 'mvtec/results.json'
    results = _read(results_path)
    expected = {**recorded, 'split': 'eval', 'shared_head_sha256': checkpoint_sha,
                'target_manifest_sha256': target['target_manifest_sha256']}
    evaluated = results['inputs']
    if (any(evaluated[key] != value for key, value in expected.items()) or not _matches_text_hash(
            args.structure_run / 'mvtec/candidate/results.json', evaluated['archived_results_sha256'])):
        raise ValueError('Expected the recorded F evaluation on the fixed MVTec manifest')
    return checkpoint, checkpoint_sha, results, _digest(results_path)


def _reproduce_f(result, archived):
    def metrics_match(before, after):
        return before.keys() == after.keys() and all(math.isclose(value, after[key], rel_tol=0, abs_tol=METRIC_TOL)
                                                    for key, value in before.items())

    original, current = archived['per_class'], result['per_class']
    per_class = {}
    for cls in sorted(original.keys() & current.keys()):
        before, after = original[cls], current[cls]
        old = {row['path']: row for row in before['diag']}
        new = {row['path']: row for row in after['diag']}
        per_class[cls] = {
            'scores_match': old.keys() == new.keys() and all(row['label'] == new[path]['label'] and math.isclose(
                row['scores']['shared_head'], new[path]['scores']['frozen'], rel_tol=1e-6, abs_tol=1e-5)
                for path, row in old.items()),
            'metrics_match': metrics_match(before['metrics']['shared_head'], after['metrics']['frozen']),
        }
    before_counts = _point(archived['matched_fpr_vs_frozen']['shared_head'])['counts']
    before_small = before_counts['small_regions'], before_counts['small_detected']
    audits = result['matched_fpr_vs_frozen']
    small_match = all((counts['small_regions'], counts['small_baseline_detected']) == before_small
                      for counts in (_point(audit)['counts'] for audit in audits.values()))
    summary = {'classes_match': set(original) == set(current), 'per_class': per_class,
               'macro_metrics_match': metrics_match(archived['means']['shared_head'], result['means']['frozen']),
               'small_regions_match_at_1pct_fpr': small_match}
    summary['passed'] = (summary['classes_match'] and summary['macro_metrics_match'] and small_match
                         and all(all(row.values()) for row in per_class.values()))
    return summary


def _comparison(result, recorded, local, structure):
    means = result['means']
    archived = {'mean': recorded['means']['shared_head']}
    names = (local, structure)
    report = {'reference_model': 'shared_head', 'baseline_reproduction': _reproduce_f(result, recorded),
              'means': {'shared_head': means['frozen'], **{name: means[name] for name in names}},
              'delta_pp_vs_f': {name: _delta(means['frozen'], means[name]) for name in names},
              'per_class_delta_pp_vs_f': {cls: {name: _delta(row['metrics']['frozen'], row['metrics'][name])
                                               for name in names} for cls, row in result['per_class'].items()},
              'matched_fpr_vs_f': result['matched_fpr_vs_frozen']}
    if report['baseline_reproduction']['passed']:
        eligibility = {}
        for name in names:
            checks = _checks(result, archived, name, strict_auroc=True)
            if name == structure:
                del checks['smp_auroc']
                checks['image_scores_identical'] = all(row['scores'][name] == row['scores']['frozen']
                                                       for info in result['per_class'].values() for row in info['diag'])
            eligibility[name] = {'checks': checks, 'passed': all(checks.values())}
        report['meets_target_criteria_vs_f'] = eligibility
    return report


def main():
    parser = _parser(__doc__)
    parser.add_argument('--f_run', type=Path, default=EXPERIMENT / 'zs_shared_evidence_12_18',
                        help='Recorded 12+18 F run with weights and MVTec results')
    args = parser.parse_args()
    model_args, inputs, target, _, groups = _reference(args, parser)
    train_counts = {cls: len(entries) for cls, entries in groups.items()}
    f_checkpoint, checkpoint_sha, f_results, f_results_sha = _recorded_f(args, inputs, target, train_counts)

    import torch

    from zero_shot.shared_layer_evidence import LOCAL_6, STRUCTURE_24, SharedLayerEvidenceModel
    from zero_shot.train_shared_layer_evidence import fit

    model = SharedLayerEvidenceModel(*model_args, f_checkpoint)
    calibration = {**model.calibration, 'structure_pixel': model.structure_stats['pixel']}
    if calibration != f_results['inputs']['calibration']:
        raise ValueError('Expected the frozen calibration recorded for F')
    inputs = {**inputs, 'protocol': 'shared_evidence_layer_additions_v1', 'training': TRAINING,
              'layer_additions': {LOCAL_6: 6, STRUCTURE_24: 24}, 'f_checkpoint_sha256': checkpoint_sha,
              'calibration': calibration}
    source = args.out / 'source'
    source.mkdir(parents=True, exist_ok=True)
    training_path = source / 'training.json'
    checkpoint = source / 'layer_additions.pth'
    if training_path.exists():
        receipt = _read(training_path)
        if receipt['inputs'] != inputs or receipt['checkpoint_sha256'] != _digest(checkpoint):
            raise ValueError(f'Layer training inputs or weights changed in {source}; choose another --out directory')
        model.additions.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    else:
        history = fit(model, args.source_root, groups, TRAINING)
        temp = checkpoint.with_suffix('.tmp')
        torch.save({name: value.detach().cpu() for name, value in model.additions.state_dict().items()}, temp)
        temp.replace(checkpoint)
        receipt = {'inputs': inputs, 'checkpoint_sha256': _digest(checkpoint), **history,
                   'training_classes': train_counts}
        _write(training_path, receipt)

    model.additions.eval()
    directory = args.out / 'mvtec'
    directory.mkdir(parents=True, exist_ok=True)
    results_path = directory / 'results.json'
    target_inputs = {**inputs, **target, 'f_results_sha256': f_results_sha, 'reference_model': 'shared_head',
                     'layer_weights_sha256': receipt['checkpoint_sha256']}
    if results_path.exists():
        results = _read(results_path)
        if results['inputs'] != target_inputs:
            raise ValueError(f'MVTec inputs changed in {directory}; choose another --out directory')
    else:
        target_groups = _groups(args.target_root, _read(args.target_manifest)['eval'])
        results = model.evaluate(args.target_root, target_groups, directory, {'frozen': calibration['z0']})
        results['inputs'] = target_inputs
        _write(results_path, results)
    report = _comparison(results, f_results, LOCAL_6, STRUCTURE_24)
    report_path = directory / 'comparison.json'
    _write(report_path, report)
    if not report['baseline_reproduction']['passed']:
        raise ValueError(f'F did not reproduce the archived cross-domain results; see {report_path}')
    print(f'F reproduced the archived MVTec results; report -> {report_path}', flush=True)


if __name__ == '__main__':
    main()
