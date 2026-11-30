"""Select pixel propagation on the source validation split, with a fixed image score."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


IMAGE_WEIGHTS = {'patch_weight': 0.25, 'relation_weight': 0.25}
DEFAULT_WEIGHTS = (0.0, 0.10, 0.25, 0.50)
AUDIT_KEYS = ('candidate_boundary_f1', 'candidate_boundary_background_fpr',
              'small_region_recall', 'region_recall', 'recovered_rate', 'lost_rate', 'background_fpr')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _summary(result):
    return {'mean': result['mean'],
            'region_audit': {key: result['region_audit'][key] for key in AUDIT_KEYS},
            'images': sum(row['n'] for row in result['per_class'].values()),
            'classes': len(result['per_class'])}


def select_candidate(candidates, ap_slack_pp, pro_tie_pp):
    """Choose using source metrics only. Input metrics are proportions."""
    baseline = candidates[0]['mean']
    eligible = [
        candidate for candidate in candidates
        if (candidate['mean']['px_ap'] >= baseline['px_ap'] - ap_slack_pp / 100
            and candidate['mean']['px_aupro'] >= baseline['px_aupro'])
    ]
    top_pro = max(candidate['mean']['px_aupro'] for candidate in eligible)

    def boundary_key(candidate):
        audit = candidate['region_audit']
        fpr = audit['candidate_boundary_background_fpr']
        recall = audit['small_region_recall']
        return (fpr if fpr is not None else math.inf,
                -recall if recall is not None else math.inf,
                -candidate['mean']['px_aupro'], -candidate['mean']['px_ap'])

    return min(
        (candidate for candidate in eligible
         if candidate['mean']['px_aupro'] >= top_pro - pro_tie_pp / 100),
        key=boundary_key,
    )


def _assert_fixed_scores(baseline, candidate):
    base_classes, candidate_classes = baseline['per_class'], candidate['per_class']
    if base_classes.keys() != candidate_classes.keys():
        raise ValueError('Evaluation classes differ')
    for cls, results in base_classes.items():
        before = results['diag']
        after = candidate_classes[cls]['diag']
        if len(before) != len(after):
            raise ValueError(f'Evaluation image counts differ in {cls}')
        for a, b in zip(before, after):
            if (a['path'], a['label']) != (b['path'], b['label']):
                raise ValueError(f'Evaluation images or labels differ in {cls}')
            if not math.isclose(a['score'], b['score'], rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f'Frozen image scores drifted for {a["path"]}')


def _run_eval(a, propagation, weight, out, *, source, thresholds=None):
    split = 'val' if source else 'eval'
    root = a.source_root if source else a.target_root
    config = {
        'checkpoint': str(a.checkpoint), 'evidence_ckpt': str(a.evidence_ckpt),
        'target_root': str(root), 'split': split, 'variant': 'a1', 'pro_mode': 'visualad',
        'image_score': 'evidence', **IMAGE_WEIGHTS, 'propagation': propagation,
        'alpha': a.alpha, 'pixel_weight': weight, 'device': a.device,
    }
    cmd = [sys.executable, '-m', 'zero_shot.eval']
    for key, value in config.items():
        cmd.extend((f'--{key}', str(value)))
    cmd.extend(('--out', str(out)))
    if source:
        config.update(manifest=str(a.source_manifest), calibrate_regions=True, audit_calibrated_regions=True)
        cmd.extend(('--manifest', str(a.source_manifest), '--calibrate_regions', '--audit_calibrated_regions'))
    else:
        config['region_thresholds'] = str(thresholds)
        cmd.extend(('--region_thresholds', str(thresholds)))

    path = out / 'results.json'
    try:
        result = _read(path)
    except (FileNotFoundError, json.JSONDecodeError):
        print(f'Evaluating {split}: {propagation}, pixel weight {weight:g}', flush=True)
        subprocess.run(cmd, check=True)
        result = _read(path)
    if any(result['config'].get(key) != value for key, value in config.items()):
        raise ValueError(f'Existing result has different settings: {path}')
    if 'region_audit' not in result or (source and 'region_thresholds' not in result):
        raise ValueError(f'Evaluation did not produce the required region diagnostics: {path}')
    return result, path


def _parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--evidence_ckpt', type=Path, required=True)
    p.add_argument('--source_root', type=Path, required=True)
    p.add_argument('--source_manifest', type=Path, required=True)
    p.add_argument('--target_root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--alpha', type=float, default=0.3)
    p.add_argument('--weights', type=float, nargs='+', default=DEFAULT_WEIGHTS)
    p.add_argument('--ap_slack_pp', type=float, default=0.10)
    p.add_argument('--pro_tie_pp', type=float, default=0.10)
    p.add_argument('--source_only', action='store_true', help='Finish after writing the source selection')
    a = p.parse_args()
    if not 0 <= a.alpha <= 1 or any(not math.isfinite(x) or x < 0
                                    for x in (*a.weights, a.ap_slack_pp, a.pro_tie_pp)):
        p.error('Alpha must be in [0,1]; weights and tolerances must be finite and non-negative')
    for key in ('checkpoint', 'evidence_ckpt', 'source_root', 'source_manifest', 'target_root', 'out'):
        setattr(a, key, getattr(a, key).resolve())
    for path in (a.checkpoint, a.evidence_ckpt, a.source_manifest):
        if not path.is_file():
            p.error(f'File not found: {path}')
    roots = (a.source_root,) if a.source_only else (a.source_root, a.target_root)
    for root in roots:
        if not root.is_dir():
            p.error(f'Dataset directory not found: {root}')
    if a.source_root == a.target_root:
        p.error('Source and target roots must differ')
    manifest = _read(a.source_manifest)
    if manifest.get('source') is not True or not manifest.get('val'):
        p.error('Expected a source manifest with a nonempty validation split')
    return a


def main():
    a = _parse()
    a.out.mkdir(parents=True, exist_ok=True)
    weights = list(dict.fromkeys((0.0, *a.weights)))
    provenance = {
        'checkpoint_sha256': _digest(a.checkpoint), 'evidence_sha256': _digest(a.evidence_ckpt),
        'source_manifest_sha256': _digest(a.source_manifest),
        'source_root': str(a.source_root), 'target_root': str(a.target_root),
        'image_weights': IMAGE_WEIGHTS, 'weights': weights, 'alpha': a.alpha,
        'ap_slack_pp': a.ap_slack_pp, 'pro_tie_pp': a.pro_tie_pp,
    }
    config_path = a.out / 'sweep_config.json'
    if config_path.exists():
        if _read(config_path) != provenance:
            raise ValueError(f'Run settings differ from {config_path}. Use a new output directory.')
    else:
        _write(config_path, provenance)

    candidates = []
    baseline = None
    for mode in ('replace', 'residual'):
        for weight in weights:
            name = f'{mode}_w{weight}'
            result, path = _run_eval(a, mode, weight, a.out / 'source' / name, source=True)
            if baseline is None:
                baseline = result
            else:
                _assert_fixed_scores(baseline, result)
            candidates.append({'propagation': mode, 'pixel_weight': weight, 'results': str(path),
                               **_summary(result)})

    selected = select_candidate(candidates, a.ap_slack_pp, a.pro_tie_pp)
    selection_path = a.out / 'selection.json'
    _write(selection_path, {'reference': candidates[0], 'selected': selected, 'candidates': candidates})
    print(f'Source selected {selected["propagation"]}, pixel weight {selected["pixel_weight"]:g} -> {selection_path}',
          flush=True)
    if a.source_only:
        return

    base, base_path = _run_eval(a, 'replace', 0.0, a.out / 'target' / 'baseline', source=False,
                               thresholds=candidates[0]['results'])
    if selected is candidates[0]:
        target, target_path = base, base_path
    else:
        target, target_path = _run_eval(a, selected['propagation'], selected['pixel_weight'],
                                        a.out / 'target' / 'selected', source=False,
                                        thresholds=selected['results'])
        _assert_fixed_scores(base, target)
    comparison_path = a.out / 'target_comparison.json'
    _write(comparison_path, {
        'reference': {'results': str(base_path), **_summary(base)},
        'selected': {'results': str(target_path), **_summary(target)},
        'delta_percentage_points': {key: 100 * (value - base['mean'][key])
                                    for key, value in target['mean'].items()},
        'region_delta_percentage_points': {
            key: 100 * (target['region_audit'][key] - base['region_audit'][key])
            for key in AUDIT_KEYS
            if target['region_audit'][key] is not None and base['region_audit'][key] is not None
        },
    })
    print(f'Saved paired target comparison -> {comparison_path}')


if __name__ == '__main__':
    main()
