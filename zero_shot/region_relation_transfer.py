"""Evaluate the saved A/F/G models on an independent target test split."""

import argparse
from pathlib import Path

from zero_shot.iterate import _checkpoint_pair
from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.region_relation_study import TRAINING
from zero_shot.saf_boundary_study import _delta, _groups
from zero_shot.saf_full_model_study import EXPERIMENT, SETTINGS


def _weights(args):
    relation, hashes, holdout = _checkpoint_pair(args.relation_selection, args.source_manifest,
                                                 _digest(args.source_manifest), roles=('structured',))
    structure = args.structure_run / 'source/structural_map.pth'
    f_checkpoint = args.f_run / 'source/shared_head.pth'
    g_checkpoint = args.g_run / 'source/region_relation.pth'
    f = _read(args.f_run / 'source/training.json')
    g = _read(args.g_run / 'source/training.json')
    signatures = {**hashes, 'checkpoint_sha256': _digest(args.checkpoint), 'structure_sha256': _digest(structure)}
    f_inputs, g_inputs = f['inputs'], g['inputs']
    source_sha = _read(args.relation_selection)['source_manifest_sha256']
    calibration = f_inputs['calibration']
    expected = {**signatures, 'source_manifest_sha256': source_sha, 'settings': SETTINGS, 'calibration': calibration}
    f_sha, g_sha = _digest(f_checkpoint), _digest(g_checkpoint)
    if (f_inputs['protocol'] != 'shared_evidence_12_18_v1' or f['checkpoint_sha256'] != f_sha
            or g_inputs['protocol'] != 'region_relation_evidence_v1' or g_inputs['training'] != TRAINING
            or g_inputs['f_checkpoint_sha256'] != f_sha or g['checkpoint_sha256'] != g_sha
            or g['training_classes'] != f['training_classes']
            or any(recorded[key] != value for recorded in (f_inputs, g_inputs) for key, value in expected.items())):
        raise ValueError('The weights or receipts do not match the recorded VisA A/F/G models')
    model_args = (args.checkpoint, relation['structured'], structure, signatures['checkpoint_sha256'],
                  holdout, args.device, f_checkpoint)
    provenance = {**expected, 'f_checkpoint_sha256': f_sha, 'g_checkpoint_sha256': g_sha}
    return model_args, g_checkpoint, provenance


def _test_entries(root, manifest):
    if manifest is None:
        path = root / 'meta.json'
        by_class = _read(path).get('test')
        if not isinstance(by_class, dict):
            raise ValueError(f'Expected a test class dictionary in {path}')
        entries = []
        for cls, rows in sorted(by_class.items()):
            for row in rows:
                if row['cls_name'] != cls:
                    raise ValueError(f'Mismatched test class {cls} in {path}')
                entries.append(row)
    else:
        test = _read(manifest)
        if test.get('source') or not test.get('eval'):
            raise ValueError(f'Expected an evaluation manifest at {manifest}')
        entries = test['eval']
    for row in entries:
        for key in ('img_path', 'mask_path') if int(row['anomaly']) else ('img_path',):
            path = Path(row[key])
            if path.is_absolute() or '..' in path.parts or not (root / path).is_file():
                raise ValueError(f'Expected a relative test file under {root}: {path}')
    return sorted(entries, key=lambda row: (row['cls_name'], row['img_path']))


def _comparison(result, variants):
    means = {name: result['means'][key] for name, key in variants.items()}
    per_class = {}
    for cls, row in result['per_class'].items():
        metrics = {name: row['metrics'][key] for name, key in variants.items()}
        hashes = {name: row['map_sha256'][key] for name, key in variants.items()}
        per_class[cls] = {'images': len(row['diag']), 'metrics': metrics, 'map_sha256': hashes,
                         'F_minus_A_pp': _delta(metrics['A'], metrics['F']),
                         'G_minus_F_pp': _delta(metrics['F'], metrics['G'])}
    if any(row['map_sha256']['F'] != row['map_sha256']['G'] for row in per_class.values()):
        raise ValueError('F/G pixel heatmaps differ')
    return {
        'inputs': result['inputs'], 'images': sum(row['images'] for row in per_class.values()),
        'classes': len(per_class), 'means': means, 'F_minus_A_pp': _delta(means['A'], means['F']),
        'G_minus_F_pp': _delta(means['F'], means['G']), 'G_minus_A_pp': _delta(means['A'], means['G']),
        'pixel_maps_identical_FG': True, 'per_class': per_class,
        'matched_fpr_vs_F': {name: result['matched_fpr_vs_frozen'][variants[name]] for name in ('A', 'G')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Original VisualAD A checkpoint')
    parser.add_argument('--target_root', type=Path, required=True, help='Target dataset directory')
    parser.add_argument('--target_manifest', type=Path, help='Optional eval manifest. Defaults to meta.json test')
    parser.add_argument('--out', type=Path, required=True, help='Dedicated results directory for this dataset')
    parser.add_argument('--source_manifest', type=Path, default=EXPERIMENT.parent / 'zero_shot/manifests/source.json')
    parser.add_argument('--relation_selection', type=Path, default=EXPERIMENT / 'zs_structured_residual/relation/selection.json')
    parser.add_argument('--structure_run', type=Path, default=EXPERIMENT / 'zs_structural_map_12_18')
    parser.add_argument('--f_run', type=Path, default=EXPERIMENT / 'zs_shared_evidence_12_18')
    parser.add_argument('--g_run', type=Path, default=EXPERIMENT / 'zs_region_relation')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    root = args.target_root.resolve()
    if not root.is_dir():
        parser.error(f'Target dataset directory does not exist: {root}')
    entries = _test_entries(root, args.target_manifest)
    groups = _groups(root, entries)
    model_args, g_checkpoint, provenance = _weights(args)

    import torch

    from zero_shot.region_relation import CANDIDATE, INDEPENDENT, RegionRelationModel

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'target_manifest.json'
    manifest = {'root': str(root), 'eval': entries}
    if manifest_path.exists():
        if _read(manifest_path) != manifest:
            raise ValueError(f'Test split changed in {out}; choose a new output directory')
    else:
        _write(manifest_path, manifest)
    inputs = {**provenance, 'protocol': 'region_relation_transfer_v1', 'device': args.device, 'split': 'eval',
              'target_root': str(root), 'target_manifest_sha256': _digest(manifest_path)}
    results_path = out / 'results.json'
    if results_path.exists():
        result = _read(results_path)
        if result['inputs'] != inputs:
            raise ValueError(f'Inputs changed in {out}; choose a new output directory')
    else:
        model = RegionRelationModel(*model_args)
        calibration = {**model.calibration, 'structure_pixel': model.structure_stats['pixel']}
        if calibration != provenance['calibration']:
            raise ValueError('Expected the archived VisA calibration')
        model.clue_projection.load_state_dict(torch.load(g_checkpoint, map_location='cpu'))
        model.clue_projection.requires_grad_(False).eval()
        result = model.evaluate_transfer(root, groups, out)
        result['inputs'] = inputs
        _write(results_path, result)
    report = _comparison(result, {'A': INDEPENDENT, 'F': 'frozen', 'G': CANDIDATE})
    _write(out / 'comparison.json', report)
    print(f'{root.name}: {report["classes"]} classes, {report["images"]} images', flush=True)
    for version, metrics in report['means'].items():
        print(f'{version}: I-AUROC={100 * metrics["smp_auroc"]:.4f} '
              f'P-AUROC={100 * metrics["px_auroc"]:.4f} P-AP={100 * metrics["px_ap"]:.4f} '
              f'PRO={100 * metrics["px_aupro"]:.4f}', flush=True)
    print(f'F/G pixel hashes match. Report: {out / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
