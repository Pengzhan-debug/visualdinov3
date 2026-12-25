"""F-only transfer with warmup image statistics and final pixel statistics."""
import argparse
from pathlib import Path
from statistics import mean

from zero_shot.pixel_sweep import _read, _write
from zero_shot.saf_boundary_study import _delta


def dual_stats(details):
    early = details['before_recalibration']['calibration']
    return {'calibration': {**details['calibration'], **{key: early[key] for key in ('z0', 'patch', 'relation')}},
            'structure_stats': details['structure_stats']}


def evaluate(model, root, groups, staging, mode, *, original_patch=None):
    if original_patch is None or mode == 'pixel':
        return _evaluate(model, root, groups, staging, mode, model.f_output)

    from zero_shot.metrics import sample_metrics, summarize
    # Record the unchanged-scale score from the same forward pass, in evaluation order.
    raw = []

    def paired(image, *, pixels):
        score, amap, unscaled = model.f_output(image, pixels=pixels, original_patch=original_patch)
        raw.append(unscaled)
        return score, amap

    results = _evaluate(model, root, groups, staging, mode, paired)
    scores = iter(raw)
    for row in results['per_class'].values():
        for item in row['diag']:
            item['scores']['fixed_scale'] = next(scores)
        values = sample_metrics([x['label'] for x in row['diag']], [x['scores']['fixed_scale'] for x in row['diag']])
        row['metrics']['fixed_scale'] = {'smp_' + k: v for k, v in values.items()}
    if next(scores, None) is not None:
        raise ValueError('Unexpected extra bypass scores')
    results['means']['fixed_scale'] = summarize([row['metrics']['fixed_scale'] for row in results['per_class'].values()])
    return results


def _evaluate(model, root, groups, staging, mode, output):
    if mode != 'image':
        def predict(image):
            yield 'F', *output(image, pixels=True)
        results = model._evaluate_predictions(root, groups, staging, ('F',), predict, audit_fpr=False)
        if mode == 'pixel':
            for row in [results['means'], *(v['metrics'] for v in results['per_class'].values())]:
                row['F'] = {k: v for k, v in row['F'].items() if k.startswith('px_')}
        return results

    from zero_shot.metrics import sample_metrics, summarize
    from zero_shot.saf_boundary import _dataset
    per_class = {}
    for cls, rows in sorted(groups.items()):
        diag = []
        images = _dataset(model.scorer, root, [{**r, 'mask_path': ''} for r in rows])
        for row, item in zip(rows, images):
            score, _ = output(item['img'].unsqueeze(0), pixels=False)
            diag.append({'path': row['img_path'], 'label': row['anomaly'], 'scores': {'F': score}})
        values = sample_metrics([x['label'] for x in diag], [x['scores']['F'] for x in diag])
        per_class[cls] = {'diag': diag, 'metrics': {'F': {'smp_' + k: v for k, v in values.items()}}}
    return {'per_class': per_class, 'means': {'F': summarize([r['metrics']['F'] for r in per_class.values()])}}


def comparison(results, early, final, split, groups, variant):
    def combine(a, c):
        return {k: a['frozen'][k] if k.startswith('smp_') else v for k, v in c['frozen'].items()}

    if any(x['per_class'].keys() != groups.keys() for x in (results, early, final)):
        raise ValueError('Inconsistent target classes')
    by_class = {}
    for cls, entries in groups.items():
        expected = [(r['img_path'], int(r['anomaly'])) for r in entries]
        current, a, c = [x['per_class'][cls] for x in (results, early, final)]
        for row in (current, a, c):
            if [(x['path'], x['label']) for x in row['diag']] != expected:
                raise ValueError(f'Test sample mismatch for {cls}')
        reference = combine(a['metrics'], c['metrics'])
        by_class[cls] = _delta(reference, current['metrics']['F'])
        if variant == 'v2_dual':
            if 'smp_auroc' in reference and any(
                    abs(x['scores']['F'] - y['scores']['frozen']) > 1e-5
                    for x, y in zip(current['diag'], a['diag'])):
                raise ValueError(f'V2 dual scores differ from warmup F for {cls}')
            if 'px_auroc' in reference and current['map_sha256']['F'] != c['map_sha256']['frozen']:
                raise ValueError(f'V2 dual maps differ from final F for {cls}')
    control = combine(early['means'], final['means'])
    measured = results['means']['F']
    return {'variant': variant, 'means': {'split_G': split, 'V2_F_dual': control, 'measured_F': measured},
            'delta_pp': {'vs_V2_F_dual': _delta(control, measured), 'vs_split_G': _delta(split, measured)},
            'per_class_delta_pp_vs_V2_F_dual': by_class}


def compare_v3(report, results, previous, bypass):
    if results['per_class'].keys() != previous['per_class'].keys():
        raise ValueError('V3 class mismatch')
    by_class = {}
    for cls, row in results['per_class'].items():
        old = previous['per_class'][cls]
        if ([(x['path'], x['label']) for x in row['diag']] !=
                [(x['path'], x['label']) for x in old['diag']]):
            raise ValueError(f'V3 sample mismatch for {cls}')
        if bypass and 'px_auroc' in old['metrics']['F']:
            if row['map_sha256']['F'] != old['map_sha256']['F']:
                raise ValueError(f'Bypass changed V3 heatmaps for {cls}')
        by_class[cls] = _delta(old['metrics']['F'], row['metrics']['F'])
    report['per_class_delta_pp_vs_V3'] = by_class
    baseline = previous['means']['F']
    measured = results['means']['F']
    report['means']['V3'] = baseline
    report['delta_pp']['vs_V3'] = _delta(baseline, measured)
    if bypass:
        fixed = {**baseline, **results['means'].get('fixed_scale', {})}
        report['means']['bypass_fixed_scale'] = fixed
        report['delta_pp']['bypass_only'] = _delta(baseline, fixed)
        report['delta_pp']['patch_recalibration_only'] = _delta(fixed, measured)


def _macro(rows):
    macro = {}
    for k in sorted({key for row in rows for key in row['means']['measured_F']}):
        valid = [row['means'] for row in rows if k in row['means']['measured_F']]
        macro[k] = {'count': len(valid), 'percent': {arm: 100 * mean(v[arm][k] for v in valid) for arm in valid[0]
                                                  if all(arm in row for row in valid)}}
    return macro


def _audit_reference(directory, inputs, variant, current):
    from zero_shot.joint_stage3 import _archived_json
    ref = _read(directory / 'receipt.json')
    cfg = ref['inputs']
    fields = ('source_dataset', 'target_dataset', 'source_manifest_sha256', 'target_manifest_sha256',
              'visualad_sha256', 'metric_mode', 'audit_version', 'audit_per_class_label')
    if cfg['protocol'] != 'joint_stage3_' + variant or any(cfg[k] != inputs[k] for k in fields):
        raise ValueError(f'Incompatible V8 reference in {directory}')
    if variant == 'v8_a' and cfg['settings'] != dict(inputs['settings'], cf_weight=0.):
        raise ValueError('V8-A and B must match except for the intervention loss')
    audit = _archived_json(directory / 'audit.json', ref['files']['audit.json'])

    def cohort(data):
        return [{k: v for k, v in row.items() if k != 'views'} for row in data['records']]
    if cohort(current) != cohort(audit) or current['summary'].keys() != audit['summary'].keys():
        raise ValueError(f'Intervention cohorts differ in {directory}')
    return audit, ref


def summarize(root, targets, variant):
    from zero_shot.joint_stage3 import _archived_json
    rows, diagnostics, audits = {}, {}, {}
    for target in targets:
        source = 'mvtec' if target == 'visa' else 'visa'
        directory = root / (source + '_source') / target
        receipt = _read(directory / 'receipt.json')
        if variant.startswith('v8_'):
            cfg = receipt['inputs']
            if (cfg['protocol'] != 'joint_stage3_' + variant or cfg['source_dataset'] != source
                    or cfg['target_dataset'] != target):
                raise ValueError(f'Unexpected audit in {directory}')
            current = _archived_json(directory / 'audit.json', receipt['files']['audit.json'])
            entry = audits[target] = {k: current[k] for k in ('images', 'normals', 'original_edits', 'summary')}
            if variant == 'v8_0':
                continue
            run = _read(directory.parent / 'source/receipt.json')
            if cfg['weights'] != run['files'] or any(cfg[k] != v for k, v in run['inputs'].items()):
                raise ValueError('V8 checkpoint mismatch')
            for arm in (['v8_0', 'v8_a'] if variant == 'v8_b' else ['v8_0']):
                control = root.parent / ('zs_joint_stage3_' + arm) / directory.parent.name / target
                if not (control / 'receipt.json').exists():
                    continue
                old, ref = _audit_reference(control, cfg, arm, current)
                entry['difference_vs_' + arm] = {k: v['mean'] - old['summary'][k]['mean']
                                                  for k, v in current['summary'].items()}
                if arm == 'v8_a':
                    baseline = _archived_json(control / 'comparison.json', ref['files']['comparison.json'])
                    a_run = _read(control.parent / 'source/receipt.json')
                    if ref['inputs']['weights'] != a_run['files']:
                        raise ValueError('V8-A checkpoint mismatch')
                    if a_run['details']['calibration_paths'] != run['details']['calibration_paths']:
                        raise ValueError('Unmatched V8 calibration cohort')
                    entry['same_warmup_statistics_as_A'] = (
                        a_run['details']['before_recalibration'] == run['details']['before_recalibration'])
                    def counts(receipt):
                        return [e['intervention']['count'] for e in receipt['details']['epochs'] if 'intervention' in e]
                    if counts(run) != counts(a_run):
                        raise ValueError('V8 augmented training counts differ')
        report = _archived_json(directory / 'comparison.json', receipt['files']['comparison.json'])
        if (report['variant'] != variant or receipt['inputs']['source_dataset'] != source
                or receipt['inputs']['target_dataset'] != target):
            raise ValueError(f'Unexpected study in {directory}')
        if variant == 'v8_b' and 'difference_vs_v8_a' in audits[target]:
            report['means']['V8_A'] = baseline['means']['measured_F']
            report['delta_pp']['vs_V8_A'] = _delta(report['means']['V8_A'], report['means']['measured_F'])
        if variant.startswith('v6_'):
            run = _read(directory.parent / 'source/receipt.json')
            if (receipt['inputs']['weights'] != run['files']
                    or run['inputs']['protocol'] != 'joint_stage3_' + variant):
                raise ValueError('V6 source checkpoint mismatch')
            diagnostics[source] = [e['gradient_stats'] for e in run['details']['epochs']]
            control = root.parent / 'zs_joint_stage3_v6_a' / directory.parent.name / target
            if variant != 'v6_a' and (control / 'receipt.json').is_file():
                ref = _read(control / 'receipt.json')
                fields = ('source_dataset', 'target_dataset', 'source_manifest_sha256',
                          'target_manifest_sha256', 'visualad_sha256', 'metric_mode')
                if (ref['inputs']['protocol'] != 'joint_stage3_v6_a' or
                        any(ref['inputs'][k] != receipt['inputs'][k] for k in fields)):
                    raise ValueError('V6-A reference protocol mismatch')
                old = _archived_json(control / 'comparison.json', ref['files']['comparison.json'])
                baseline = old['means']['measured_F']
                report['means']['V6_A'] = baseline
                report['delta_pp']['vs_V6_A'] = _delta(baseline, report['means']['measured_F'])
        rows[target] = {k: report[k] for k in ('means', 'delta_pp')}
    macro = _macro(rows.values())
    for k in macro:
        print(k, macro[k]['percent'])
    result = {'variant': variant, 'macro': macro, 'datasets': rows}
    if diagnostics:
        result['gradient_stats'] = diagnostics
    if audits:
        from zero_shot.joint_stage3 import MEDICAL
        result['audits'] = audits
        result['by_domain'] = {domain: _macro([row for k, row in rows.items() if (k in MEDICAL) == medical])
                               for domain, medical in [('industrial', False), ('medical', True)]}
    return result


if __name__ == '__main__':
    from zero_shot.joint_stage3 import GUIDANCE, TARGETS, V6, V8
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--variant', choices=('v2_dual', 'v3', 'v3_bypass', 'v4', *GUIDANCE, *V6, 'v7_cross', *V8), required=True)
    parser.add_argument('--targets', nargs='+', choices=TARGETS, required=True)
    args = parser.parse_args()
    name = 'summary.json' if set(args.targets) == set(TARGETS) else 'summary_subset.json'
    _write(args.root / name, summarize(args.root, args.targets, args.variant))
