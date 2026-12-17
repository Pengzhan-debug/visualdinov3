"""Paired comparison of two source calibration snapshots with G off/on."""

import argparse
from pathlib import Path
from statistics import mean

from zero_shot.joint_stage3 import TARGETS, _archived_json
from zero_shot.pixel_sweep import _read, _write
from zero_shot.saf_boundary_study import _delta


def _metrics(early, final, candidate):
    arms = {'A': early['frozen'], 'B': early[candidate], 'C': final['frozen'], 'D': final[candidate]}
    if any(row.keys() != arms['A'].keys() for row in arms.values()):
        raise ValueError('Calibration arms have different metric sets')
    changes = {f'{a}_minus_{b}': _delta(arms[b], arms[a]) for a, b in ('AC', 'BD', 'BA', 'DC')}
    return {'means': arms, 'delta_pp': changes}


def compare(early, final, candidate):
    if early['per_class'].keys() != final['per_class'].keys():
        raise ValueError('Different V2 test classes')
    report = _metrics(early['means'], final['means'], candidate)
    report['per_class'] = {}
    for cls, row in early['per_class'].items():
        old = final['per_class'][cls]
        if ([(x['path'], x['label']) for x in row['diag']] !=
                [(x['path'], x['label']) for x in old['diag']]):
            raise ValueError(f'Different V2 images or labels for {cls}')
        for item in (row, old):
            if 'px_auroc' in item['metrics']['frozen']:
                hashes = item['map_sha256']
                if hashes['frozen'] != hashes[candidate]:
                    raise ValueError(f'G changed pixel predictions for {cls}')
        report['per_class'][cls] = _metrics(row['metrics'], old['metrics'], candidate)
    return report


def summarize(root, targets):
    datasets = {}
    for target in targets:
        source = 'mvtec' if target == 'visa' else 'visa'
        run = root / f'{source}_source' / target
        receipt = _read(run / 'receipt.json')
        inputs = receipt['inputs']
        if (inputs['protocol'] != 'joint_stage3_v2_warmup_stats' or inputs['target_dataset'] != target
                or inputs['source_dataset'] != source):
            raise ValueError(f'Wrong source or target in {run}')
        report = _archived_json(run / 'comparison.json', receipt['files']['comparison.json'])
        study = report['calibration_study']
        datasets[target] = {'source': source, 'means': {**study['means'], 'split_G': report['means']['G'],
                                                       'v1_G': report['means']['G_v1']},
                            'delta_pp': study['delta_pp']}
    keys = sorted({k for row in datasets.values() for k in row['means']['A']})
    macro = {}
    for key in keys:
        rows = [row['means'] for row in datasets.values() if key in row['means']['A']]
        macro[key] = {'count': len(rows), 'percent': {arm: 100 * mean(r[arm][key] for r in rows)
                                                     for arm in rows[0]}}
        print(key, macro[key]['percent'])
    return {'arms': {'A': 'warmup F', 'B': 'warmup G', 'C': 'final F', 'D': 'final G'},
            'macro': macro, 'datasets': datasets}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--targets', nargs='+', choices=TARGETS, required=True)
    args = parser.parse_args()
    filename = 'summary.json' if set(args.targets) == set(TARGETS) else 'summary_subset.json'
    _write(args.root / filename, summarize(args.root, args.targets))
