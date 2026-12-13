"""Image-level evaluation of the saved G model on maskless medical test splits.

The archived G weights are loaded and verified exactly as in
`region_relation_transfer`; only sample metrics are reported because the
substituted datasets carry no anomaly masks.
"""

import argparse
from pathlib import Path

import numpy as np

from zero_shot.metrics import sample_metrics, summarize
from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.region_relation import CANDIDATE, RegionRelationModel
from zero_shot.region_relation_transfer import _weights
from zero_shot.saf_boundary import _dataset
from zero_shot.saf_full_model_study import EXPERIMENT

OCT17_LAYOUT = (('CNV', 1), ('DME', 1), ('DRUSEN', 1), ('NORMAL', 0))


def _manifest(root, layout):
    entries = []
    if layout == 'meta':
        by_class = _read(root / 'meta.json').get('test')
        if not isinstance(by_class, dict):
            raise ValueError(f'Expected a test class dictionary in {root / "meta.json"}')
        for cls, rows in sorted(by_class.items()):
            for row in rows:
                if row['cls_name'] != cls:
                    raise ValueError(f'Mismatched test class {cls} in {root}')
                entries.append(row)
    elif layout == 'oct17':
        for name, anomaly in OCT17_LAYOUT:
            folder = root / name
            if not folder.is_dir():
                raise ValueError(f'Expected the OCT17 class directory {folder}')
            for path in sorted(folder.iterdir()):
                entries.append({'img_path': str(path.relative_to(root)), 'mask_path': '',
                                'cls_name': 'oct', 'specie_name': name, 'anomaly': anomaly})
    else:
        raise ValueError(f'Unknown layout: {layout}')
    for row in entries:
        path = Path(row['img_path'])
        if path.is_absolute() or '..' in path.parts or not (root / path).is_file():
            raise ValueError(f'Expected a relative test file under {root}: {path}')
    labels = {int(row['anomaly']) for row in entries}
    if labels != {0, 1}:
        raise ValueError(f'Expected normal and abnormal images, found labels {sorted(labels)}')
    return sorted(entries, key=lambda row: (row['cls_name'], row['img_path']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Original VisualAD base checkpoint used by G')
    parser.add_argument('--target_root', type=Path, required=True, help='Target dataset directory')
    parser.add_argument('--layout', choices=('meta', 'oct17'), default='meta',
                        help='meta: use meta.json test entries; oct17: scan CNV/DME/DRUSEN/NORMAL')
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
    entries = _manifest(root, args.layout)
    model_args, g_checkpoint, provenance = _weights(args)

    import torch

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'root': str(root), 'eval': entries}
    manifest_path = out / 'target_manifest.json'
    if manifest_path.exists():
        if _read(manifest_path) != manifest:
            raise ValueError(f'Test split changed in {out}; choose a new output directory')
    else:
        _write(manifest_path, manifest)
    inputs = {**provenance, 'protocol': 'region_relation_g_medical_v1', 'device': args.device,
              'split': 'eval', 'layout': args.layout, 'target_root': str(root),
              'target_manifest_sha256': _digest(manifest_path), 'metrics': 'sample-only'}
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
        groups = {}
        for row in entries:
            groups.setdefault(row['cls_name'], []).append(row)
        per_class = {}
        for cls, rows in sorted(groups.items()):
            ds = _dataset(model.scorer, root, rows)
            diag = []
            for i, item in enumerate(ds):
                _, score, _ = next(model._relation_predictions(item['img'].unsqueeze(0), reference=False))
                diag.append({'path': rows[i]['img_path'], 'label': int(item['anomaly']), 'score': float(score)})
            labels = [row['label'] for row in diag]
            metrics = sample_metrics(labels, [row['score'] for row in diag])
            per_class[cls] = {'images': len(diag), 'metrics': metrics, 'diag': diag}
            print(f'Medical evaluation {cls} ({len(ds)} images)', flush=True)
        means = summarize([row['metrics'] for row in per_class.values()])
        result = {'inputs': inputs, 'means': means, 'per_class': per_class}
        _write(results_path, result)
    report = {'model': 'G', 'inputs': result['inputs'], 'classes': len(result['per_class']),
              'images': sum(row['images'] for row in result['per_class'].values()),
              'macro_average': result['means'],
              'per_class': {cls: {'images': row['images'], 'metrics': row['metrics'],
                                  'normal': sum(1 for r in row['diag'] if r['label'] == 0),
                                  'abnormal': sum(1 for r in row['diag'] if r['label'] == 1)}
                            for cls, row in result['per_class'].items()}}
    _write(out / 'summary.json', report)
    print(f'{root.name}: {report["classes"]} classes, {report["images"]} images', flush=True)
    metrics = report['macro_average']
    print(f'G: I-AUROC={100 * metrics["auroc"]:.4f} I-AP={100 * metrics["ap"]:.4f} '
          f'I-F1={100 * metrics["f1"]:.4f}', flush=True)
    print(f'Report: {out / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
