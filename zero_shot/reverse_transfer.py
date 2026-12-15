"""Train VisualAD, F and G on MVTec AD, then compare them on VisA 1cls test."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.region_relation_study import TRAINING as G_TRAINING
from zero_shot.saf_boundary_study import _delta, _groups
from zero_shot.shared_evidence_study import TRAINING as F_TRAINING


HOLDOUT = ('bottle', 'grid', 'transistor')
BASE = ('--train_dataset', 'mvtec', '--image_size', '518', '--stage1_epochs', '3', '--stage2_epochs', '6',
        '--seed', '111', '--batch_size', '8', '--save_freq', '10')
EVIDENCE = ('--patch_input', 'dino', '--patch_layers', '12', '18', '--seed', '42',
            '--epochs', '5', '--pairs_per_epoch', '400', '--calibration_per_class', '8')
RELATION = ('--holdout_classes', *HOLDOUT, '--structured_negatives', '--seed', '42',
            '--epochs', '5', '--pairs_per_epoch', '400', '--calibration_per_class', '8')
STRUCTURE = {'layers': [12, 18], 'seed': 42, 'epochs': 5, 'steps_per_epoch': 300,
             'calibration_per_class': 8, 'patch_ratio': 0.01, 'edit_grids': [4, 6], 'min_edit_pixels': 64}
MODELS = {'visualad': 'VisualAD', 'frozen': 'F', 'region_relation': 'G'}


def _command(*args):
    subprocess.run([sys.executable, '-u', *(str(arg) for arg in args)], check=True)


def _fixed_json(path, record):
    if path.exists():
        if _read(path) != record:
            raise ValueError(f'Inputs changed for {path}; choose a new --out directory')
    else:
        _write(path, record)


def _stage(directory, inputs, filenames, run):
    receipt = directory / 'receipt.json'
    if directory.exists():
        saved = _read(receipt)
        hashes = {name: _digest(directory / name) for name in filenames}
        if saved['inputs'] != inputs or saved['files'] != hashes:
            raise ValueError(f'Stage inputs or files changed in {directory}; choose a new --out directory')
        print(f'Reusing {directory}', flush=True)
        return hashes
    print(f'Running {directory.name}', flush=True)
    with TemporaryDirectory(prefix=f'.{directory.name}-', dir=directory.parent) as tmp:
        staging = Path(tmp) / directory.name
        staging.mkdir()
        details = run(staging)
        hashes = {name: _digest(staging / name) for name in filenames}
        _write(staging / receipt.name, {'inputs': inputs, 'files': hashes, 'details': details})
        staging.rename(directory)
    return hashes


def _validate_files(root, rows, *, require_masks=True):
    for row in rows:
        keys = ('img_path', 'mask_path') if require_masks and int(row['anomaly']) else ('img_path',)
        for key in keys:
            path = Path(row[key])
            if path.is_absolute() or '..' in path.parts or not (root / path).is_file():
                raise ValueError(f'Expected a relative dataset file under {root}: {path}')


def _source(root, output):
    from zero_shot.manifest import build_source_manifest

    manifest_path = output / 'source_manifest.json'
    if not manifest_path.exists():
        with TemporaryDirectory(dir=output) as tmp:
            manifest = build_source_manifest(root, Path(tmp) / manifest_path.name, seed=42, val_ratio=0.2)
            _write(manifest_path, manifest)
    manifest = _read(manifest_path)
    if manifest.get('source') is not True or Path(manifest['root']).resolve() != root:
        raise ValueError('Source manifest does not describe this MVTec root')
    train, val = manifest['train'], manifest['val']
    _validate_files(root, train + val)
    _groups(root, train + val)  # Checks path uniqueness and both labels for all classes.
    _groups(root, val, HOLDOUT)
    return manifest_path, manifest


def _visa_test(root, csv_path):
    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'object', 'split', 'label', 'image', 'mask'}.issubset(reader.fieldnames or ()):
            raise ValueError(f'Expected the official VisA 1cls columns in {csv_path}')
        entries = []
        for row in reader:
            if row['split'] != 'test':
                continue
            if row['label'] not in ('normal', 'anomaly'):
                raise ValueError(f'Unknown VisA label in {csv_path}: {row["label"]}')
            abnormal = row['label'] == 'anomaly'
            entries.append({'cls_name': row['object'], 'anomaly': int(abnormal), 'specie_name': '',
                            'img_path': row['image'], 'mask_path': row['mask'] if abnormal else ''})
    _validate_files(root, entries)
    return sorted(entries, key=lambda row: (row['cls_name'], row['img_path']))


def _fit_models(root, source, manifest_path, manifest, device):
    import torch

    from zero_shot.iterate import _evidence_settings
    from zero_shot.region_relation import RegionRelationModel
    from zero_shot.shared_evidence import SharedEvidenceModel
    from zero_shot.train_region_relation import fit as fit_region
    from zero_shot.train_shared_evidence import fit as fit_shared
    from zero_shot.train_structural_map import fit as fit_structure

    db = {'source_root': str(root), 'manifest_sha256': _digest(manifest_path), 'device': device}
    base, local, relation, structure, shared, region = (source / name for name in
        ('visualad', 'local', 'relation', 'structure', 'F', 'G'))

    checkpoint = base / 'final_model.pth'
    base_hash = _stage(base, {**db, 'config': list(BASE)}, (checkpoint.name,), lambda out: _command(
        'train_twostagetrain.py', '--train_data_path', root, '--train_manifest', manifest_path,
        '--save_path', out, '--device', device, *BASE))
    local_path = local / 'evidence.pth'
    local_hash = _stage(local, {**db, 'visualad': base_hash, 'config': list(EVIDENCE)}, (local_path.name,),
                        lambda out: _command('-m', 'zero_shot.train_evidence', '--checkpoint', checkpoint,
                            '--source_root', root, '--manifest', manifest_path, '--out', out, '--device', device, *EVIDENCE))
    relation_path = relation / '4x4_structured.pth'
    relation_hash = _stage(relation, {**db, 'local': local_hash, 'config': list(RELATION)},
                           ('selection.json', '4x4.pth', relation_path.name), lambda out: _command(
                               '-m', 'zero_shot.train_relation', '--evidence_ckpt', local_path,
                               '--source_root', root, '--manifest', manifest_path, '--out', out, '--device', device, *RELATION))
    relation_report = _read(relation / 'selection.json')
    if (relation_report['source_manifest_sha256'] != db['manifest_sha256']
            or relation_report['evidence_sha256'] != local_hash[local_path.name]
            or relation_report['candidates']['4x4_structured']['sha256'] != relation_hash[relation_path.name]
            or set(relation_report['holdout_classes']) != set(HOLDOUT)):
        raise ValueError('Structured relation weights do not match this MVTec experiment')
    artifact = torch.load(relation_path, map_location='cpu')
    profile = _evidence_settings(artifact, base_hash[checkpoint.name])
    del artifact
    groups = _groups(root, manifest['train'], relation_report['training_classes'])
    if set(groups).intersection(HOLDOUT):
        raise ValueError('Head training contains reserved relation validation classes')
    structure_path = structure / 'structural_map.pth'
    structure_hash = _stage(structure, {**db, 'relation': relation_hash, 'config': STRUCTURE}, (structure_path.name,),
                            lambda out: fit_structure(out / structure_path.name, root, manifest,
                                                      list(HOLDOUT), profile, device, STRUCTURE))
    model_args = (checkpoint, relation_path, structure_path, base_hash[checkpoint.name], HOLDOUT, device)
    feature_inputs = {**db, 'visualad': base_hash, 'local': local_hash,
                      'relation': relation_hash, 'structure': structure_hash}

    def fit_projection(out, name, model, layer, fit, settings):
        history = fit(model, root, groups, settings)
        torch.save({key: value.detach().cpu() for key, value in layer.state_dict().items()}, out / name)
        return {**history, 'calibration': {**model.calibration, 'structure_pixel': model.structure_stats['pixel']},
                'training_classes': {cls: len(rows) for cls, rows in groups.items()}}

    shared_path = shared / 'shared_head.pth'

    def train_f(out):
        model = SharedEvidenceModel(*model_args)
        return fit_projection(out, shared_path.name, model, model.head, fit_shared, F_TRAINING)

    f_hash = _stage(shared, {**feature_inputs, 'config': F_TRAINING}, (shared_path.name,), train_f)
    g_path = region / 'region_relation.pth'

    def train_g(out):
        model = RegionRelationModel(*model_args, shared_path)
        return fit_projection(out, g_path.name, model, model.clue_projection, fit_region, G_TRAINING)

    g_hash = _stage(region, {**feature_inputs, 'F': f_hash, 'config': G_TRAINING}, (g_path.name,), train_g)
    source_record = {**feature_inputs, 'F': f_hash, 'G': g_hash,
                     'relation_source_preference': relation_report['selected'], 'used_relation': '4x4_structured'}
    _fixed_json(source / 'summary.json', source_record)
    return (*model_args, shared_path), g_path, source_record


def _comparison(result):
    pairs = {'F_minus_VisualAD': ('F', 'VisualAD'), 'G_minus_F': ('G', 'F'),
             'G_minus_VisualAD': ('G', 'VisualAD')}

    def deltas(metrics):
        return {label: _delta(metrics[reference], metrics[arm]) for label, (arm, reference) in pairs.items()}

    maps_match = {cls: row['map_sha256']['F'] == row['map_sha256']['G'] for cls, row in result['per_class'].items()}
    if not all(maps_match.values()):
        raise ValueError('Expected identical F and G pixel heatmaps')
    changes = deltas(result['means'])
    gain = changes['G_minus_VisualAD']
    return {'means': result['means'], 'delta_pp': changes, 'pixel_maps_identical_F_G': maps_match,
            'per_class_delta_pp': {cls: deltas(row['metrics']) for cls, row in result['per_class'].items()},
            'both_auroc_improved': gain['smp_auroc'] > 0 and gain['px_auroc'] > 0,
            'px_ap_and_pro_non_decreasing': gain['px_ap'] >= 0 and gain['px_aupro'] >= 0}


def _evaluate(out, root, groups, model_args, checkpoint, provenance):
    import torch

    from zero_shot.region_relation import RegionRelationModel

    model = RegionRelationModel(*model_args)
    model.clue_projection.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    model.clue_projection.requires_grad_(False).eval()

    def predictions(image):
        for name, score, amap in model._relation_predictions(image, visualad=True):
            yield MODELS[name], score, amap

    result = model._evaluate_predictions(root, groups, out, tuple(MODELS.values()), predictions)
    result['inputs'] = provenance
    _write(out / 'results.json', result)
    _write(out / 'comparison.json', _comparison(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mvtec_root', type=Path, required=True)
    parser.add_argument('--visa_root', type=Path, required=True)
    parser.add_argument('--visa_csv', type=Path, help='Default: <visa_root>/split_csv/1cls.csv')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--prepare_only', action='store_true', help='Verify dataset layout before submitting GPU work')
    args = parser.parse_args()
    mvtec, visa, out = (value.resolve() for value in (args.mvtec_root, args.visa_root, args.out))
    if mvtec == visa or not (mvtec / 'meta.json').is_file() or not visa.is_dir():
        parser.error('Use distinct roots, with an MVTec meta.json and extracted VisA test data')
    visa_csv = (args.visa_csv or visa / 'split_csv/1cls.csv').resolve()
    if not visa_csv.is_file():
        parser.error(f'Official VisA test CSV not found: {visa_csv}')
    target_rows = _visa_test(visa, visa_csv)
    target_groups = _groups(visa, target_rows)
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'source'
    source.mkdir(exist_ok=True)
    _fixed_json(source / 'inputs.json', {'protocol': 'mvtec_to_visa_v1', 'source_root': str(mvtec),
                'meta_sha256': _digest(mvtec / 'meta.json'), 'source_split_seed': 42, 'source_val_fraction': 0.2})
    source_path, manifest = _source(mvtec, source)
    target_path = out / 'visa_test_manifest.json'
    _fixed_json(target_path, {'root': str(visa), 'official_csv_sha256': _digest(visa_csv), 'eval': target_rows})
    print(f'MVTec: {len(manifest["train"])} training, {len(manifest["val"])} validation; '
          f'VisA: {len(target_rows)} tests, {len(target_groups)} classes', flush=True)
    if args.prepare_only:
        return

    model_args, g_checkpoint, signatures = _fit_models(mvtec, source, source_path, manifest, args.device)
    inputs = {**signatures, 'target_root': str(visa), 'target_manifest_sha256': _digest(target_path),
              'pixel_metrics': 'visualad', 'protocol': 'mvtec_to_visa_v1'}
    results_dir = out / 'visa'
    _stage(results_dir, inputs, ('results.json', 'comparison.json'), lambda staging: _evaluate(
        staging, visa, target_groups, model_args, g_checkpoint, inputs))
    report = _read(results_dir / 'comparison.json')
    for name, scores in report['means'].items():
        print(f'{name}: I-AUROC={scores["smp_auroc"]:.2%} P-AUROC={scores["px_auroc"]:.2%} '
              f'P-AP={scores["px_ap"]:.2%} PRO={scores["px_aupro"]:.2%}', flush=True)
    print(f'Comparison: {results_dir / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
