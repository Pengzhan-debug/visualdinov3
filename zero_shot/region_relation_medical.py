"""Evaluation of the saved G model on medical test splits.

The archived G weights are loaded and verified exactly as in
`region_relation_transfer`. ``--metrics sample`` reports image AUROC/AP/F1 for
maskless splits; ``--metrics pixel`` reports pixel AUROC/AP/F1/AUPRO against
the anomaly masks of lesion-segmentation splits that carry no normal images.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from zero_shot.metrics import pixel_metrics, sample_metrics, summarize
from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.region_relation import CANDIDATE, RegionRelationModel
from zero_shot.region_relation_transfer import _weights
from zero_shot.saf_boundary import _dataset
from zero_shot.saf_full_model_study import EXPERIMENT

OCT17_LAYOUT = (('CNV', 1), ('DME', 1), ('DRUSEN', 1), ('NORMAL', 0))


def _manifest(root, layout, metrics):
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
    if metrics == 'sample':
        if labels != {0, 1}:
            raise ValueError(f'Expected normal and abnormal images, found labels {sorted(labels)}')
    else:
        anomalies = [row for row in entries if int(row['anomaly'])]
        if not anomalies:
            raise ValueError('Expected at least one abnormal image with an anomaly mask')
        for row in anomalies:
            mask = row.get('mask_path') or ''
            if not mask or not (root / mask).is_file():
                raise ValueError(f'Expected an anomaly mask for {row["img_path"]}')
    return sorted(entries, key=lambda row: (row['cls_name'], row['img_path']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Original VisualAD base checkpoint used by G')
    parser.add_argument('--target_root', type=Path, required=True, help='Target dataset directory')
    parser.add_argument('--layout', choices=('meta', 'oct17'), default='meta',
                        help='meta: use meta.json test entries; oct17: scan CNV/DME/DRUSEN/NORMAL')
    parser.add_argument('--metrics', choices=('sample', 'pixel'), default='sample',
                        help='sample: image-level on maskless splits; pixel: mask metrics on lesion splits')
    parser.add_argument('--pixel_size', type=int, help='Optional square grid size for pixel metrics only')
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
    if args.pixel_size is not None and args.pixel_size < 1:
        parser.error('--pixel_size must be positive')
    entries = _manifest(root, args.layout, args.metrics)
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
              'target_manifest_sha256': _digest(manifest_path),
              'metrics': 'sample-only' if args.metrics == 'sample' else 'pixel-only'}
    if args.pixel_size is not None:
        inputs['pixel_size'] = args.pixel_size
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
        native = model.scorer.image_size
        size = native if args.pixel_size is None else args.pixel_size
        if not 1 <= size <= native:
            raise ValueError(f'Pixel metric grid size must be in [1, {native}]')
        grid = (size, size)
        reduce_grid = size != native
        per_class = {}
        for cls, rows in sorted(groups.items()):
            ds = _dataset(model.scorer, root, rows)
            diag = []
            masks = np.empty((len(ds), *grid), dtype=bool) if args.metrics == 'pixel' else None
            amaps = np.empty(masks.shape, dtype=np.float32) if masks is not None else None
            for i, item in enumerate(ds):
                _, score, amap = next(model._relation_predictions(item['img'].unsqueeze(0), reference=False))
                if masks is not None:
                    mask = F.adaptive_max_pool2d(item['img_mask'], grid) if reduce_grid else item['img_mask']
                    masks[i] = mask[0].numpy() > 0.5
                    if reduce_grid:
                        amap = F.adaptive_avg_pool2d(torch.from_numpy(amap)[None], grid)[0].numpy()
                    amaps[i] = amap
                diag.append({'path': rows[i]['img_path'], 'label': int(item['anomaly']), 'score': float(score)})
            if masks is not None:
                pixel = pixel_metrics(masks, amaps, pro_mode='visualad')
                metrics = {f'px_{key}': value for key, value in pixel.items()}
            else:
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
    if args.metrics == 'pixel':
        report['pixel_grid'] = size
    _write(out / 'summary.json', report)
    print(f'{root.name}: {report["classes"]} classes, {report["images"]} images', flush=True)
    metrics = report['macro_average']
    if args.metrics == 'pixel':
        print(f'G: P-AUROC={100 * metrics["px_auroc"]:.4f} P-AP={100 * metrics["px_ap"]:.4f} '
              f'P-F1={100 * metrics["px_f1"]:.4f} PRO={100 * metrics["px_aupro"]:.4f}', flush=True)
    else:
        print(f'G: I-AUROC={100 * metrics["auroc"]:.4f} I-AP={100 * metrics["ap"]:.4f} '
              f'I-F1={100 * metrics["f1"]:.4f}', flush=True)
    print(f'Report: {out / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
