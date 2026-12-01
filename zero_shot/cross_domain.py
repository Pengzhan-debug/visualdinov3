"""Evaluate the official VisualAD weights and a frozen source model on one target manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from zero_shot.pixel_sweep import IMAGE_WEIGHTS, _digest, _read, _write


def compare(reference, candidate, *, frozen_pixels=False):
    if reference['config']['image_size'] != candidate['config']['image_size']:
        raise ValueError('The checkpoints use different evaluation image sizes')
    before, after = reference['per_class'], candidate['per_class']
    if before.keys() != after.keys():
        raise ValueError('Target classes differ')
    for cls, baseline in before.items():
        left = [(row['path'], row['label']) for row in baseline['diag']]
        right = [(row['path'], row['label']) for row in after[cls]['diag']]
        if left != right:
            raise ValueError(f'Target images or labels differ in {cls}')
        if frozen_pixels and baseline['map_sha256'] != after[cls]['map_sha256']:
            raise ValueError(f'Relation-only evaluation changed the pixel maps in {cls}')
    return {key: 100 * (value - reference['mean'][key]) for key, value in candidate['mean'].items()}


def _evaluate(out, common, options, signatures):
    out.mkdir(parents=True, exist_ok=True)
    inputs = {**common, **options}
    provenance = {'config': inputs, 'inputs': signatures}
    provenance_path = out / 'inputs.json'
    if provenance_path.exists() and _read(provenance_path) != provenance:
        raise ValueError(f'Run inputs changed for {out}. Use a new output directory.')
    _write(provenance_path, provenance)

    path = out / 'results.json'
    if not path.is_file():
        cmd = [sys.executable, '-m', 'zero_shot.eval', '--out', str(out)]
        for key, value in inputs.items():
            cmd.append(f'--{key}')
            if isinstance(value, list):
                cmd.extend(map(str, value))
            elif value is not True:
                cmd.append(str(value))
        subprocess.run(cmd, check=True)
    result = _read(path)
    if any(result['config'].get(key) != value for key, value in inputs.items()):
        raise ValueError(f'Saved results do not match the evaluation options: {path}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official_checkpoint', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--evidence_ckpt', required=True, type=Path)
    p.add_argument('--target_root', required=True, type=Path)
    p.add_argument('--target_manifest', type=Path, help='Optional existing manifest with an eval split')
    p.add_argument('--relation_selection', type=Path, help='Source-only selection.json from train_relation')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--matched_fpr', nargs='+', type=float, default=[0.01, 0.04])
    a = p.parse_args()
    for key in ('official_checkpoint', 'checkpoint', 'evidence_ckpt', 'target_root',
                'target_manifest', 'relation_selection', 'out'):
        path = getattr(a, key)
        if path is not None:
            setattr(a, key, path.resolve())
    if any(not 0 < rate < 1 for rate in a.matched_fpr):
        p.error('Matched FPRs must be in (0, 1)')
    if not a.target_root.is_dir() or not all(path.is_file() for path in
                                           (a.official_checkpoint, a.checkpoint, a.evidence_ckpt)):
        p.error('Expected a target dataset directory and three checkpoint files')

    source_selection = _read(a.relation_selection) if a.relation_selection else None
    chosen = None
    chosen_sha = None
    evidence_sha = _digest(a.evidence_ckpt)
    if source_selection is not None:
        if source_selection['evidence_sha256'] != evidence_sha:
            p.error('Source relation selection was trained against a different deployed evidence checkpoint')
        if Path(source_selection['config']['source_root']).resolve() == a.target_root:
            p.error('Source and target dataset roots must differ')
        if source_selection['selected'] == '4x4_8x8':
            candidate = source_selection['candidates']['4x4_8x8']
            chosen = a.relation_selection.parent / candidate['checkpoint']
            if not chosen.is_file():
                p.error(f'Selected relation checkpoint missing: {chosen}')
            chosen_sha = _digest(chosen)
            if chosen_sha != candidate['sha256']:
                p.error('Selected relation checkpoint differs from the source selection')
        elif source_selection['selected'] != 'deployed':
            p.error('Unknown source relation selection')

    a.out.mkdir(parents=True, exist_ok=True)
    if a.target_manifest is None:
        from zero_shot.manifest import build_target_manifest

        a.target_manifest = a.out / 'target_manifest.json'
        build_target_manifest(a.target_root, a.target_manifest)
    manifest = _read(a.target_manifest)
    if manifest.get('source') or not manifest.get('eval'):
        p.error('Expected a target manifest with a nonempty eval split')

    common = {'target_root': str(a.target_root), 'manifest': str(a.target_manifest),
              'device': a.device, 'pro_mode': 'visualad'}
    data = {'manifest_sha256': _digest(a.target_manifest)}
    official = _evaluate(a.out / 'official', common,
                         {'checkpoint': str(a.official_checkpoint), 'visualad_baseline': True},
                         {**data, 'checkpoint_sha256': _digest(a.official_checkpoint)})
    options = {'checkpoint': str(a.checkpoint), 'evidence_ckpt': str(a.evidence_ckpt),
               'variant': 'a1', 'image_score': 'evidence', **IMAGE_WEIGHTS,
               'pixel_weight': 0.5, 'map_digest': True}
    inputs = {**data, 'checkpoint_sha256': _digest(a.checkpoint), 'evidence_sha256': evidence_sha}
    baseline = _evaluate(a.out / 'deployed', common, {**options, 'matched_fpr': a.matched_fpr}, inputs)
    report = {'official': official['mean'], 'deployed': baseline['mean'],
              'deployed_vs_official_pp': compare(official, baseline),
              'pixel_diagnostics': baseline['matched_fpr_audit']}
    if source_selection is not None:
        report['source_relation_selection'] = source_selection['selected']
        report['source_relation_selection_sha256'] = _digest(a.relation_selection)
    if chosen is not None:
        candidate = _evaluate(a.out / 'multiscale', common, {**options, 'evidence_ckpt': str(chosen)},
                              {**inputs, 'evidence_sha256': chosen_sha})
        report['multiscale'] = candidate['mean']
        report['multiscale_vs_deployed_pp'] = compare(baseline, candidate, frozen_pixels=True)
        report['multiscale_vs_official_pp'] = compare(official, candidate)
    path = a.out / 'comparison.json'
    _write(path, report)
    print(f'Saved cross-domain comparison -> {path}')


if __name__ == '__main__':
    main()
