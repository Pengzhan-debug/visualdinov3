"""Compare joint stage 3 with archived runs in either source direction."""

import argparse
from hashlib import sha256
from pathlib import Path

from zero_shot.pixel_sweep import _digest, _read, _write
from zero_shot.reverse_transfer import HOLDOUT, _fixed_json, _stage, _validate_files
from zero_shot.saf_boundary_study import _delta, _groups
from zero_shot.shared_evidence_study import TRAINING as F_TRAINING


DEFAULT_ARCHIVE = Path('experiment/zs_mvtec_to_visa')
EXPERIMENT = DEFAULT_ARCHIVE.parent
INDUSTRIAL = ('mpdd', 'btad', 'dagm', 'dtd', 'sdd')
MEDICAL = ('brain_mri', 'headct', 'OCT17', 'clinicdb', 'endo', 'Kvasir')
TARGETS = ('visa', 'mvtec', *INDUSTRIAL, *MEDICAL)
SETTINGS = {key: F_TRAINING[key] for key in ('seed', 'pairs_per_step', 'image_margin', 'keep_teacher_gap',
                                            'anchor_weight', 'region_margin', 'background_fraction',
                                            'region_weight', 'edit_grids', 'min_edit_pixels', 'edit_weight',
                                            'photometric_span', 'background_weight')}
SETTINGS.update(calibration_per_class=8, head_lr=3e-4, relation_lr=3e-4, projection_lr=1e-4)


def _archived_json(path, expected):
    contents = path.read_bytes()
    if expected not in (sha256(contents).hexdigest(), sha256(contents.replace(b'\r\n', b'\n')).hexdigest()):
        raise ValueError(f'Archive hash mismatch for {path}')
    return _read(path)


def _reference(archive, checkpoint):
    receipt = _read(archive / 'visa/receipt.json')
    inputs = receipt['inputs']
    manifest = _archived_json(archive / 'source/source_manifest.json', inputs['manifest_sha256'])
    target = _archived_json(archive / 'visa_test_manifest.json', inputs['target_manifest_sha256'])
    report = _archived_json(archive / 'visa/comparison.json', receipt['files']['comparison.json'])
    old_result = _archived_json(archive / 'visa/results.json', receipt['files']['results.json'])
    baseline_hash = _digest(checkpoint)
    if (inputs['protocol'] != 'mvtec_to_visa_v1' or inputs['pixel_metrics'] != 'visualad'
            or inputs['visualad']['final_model.pth'] != baseline_hash or manifest.get('source') is not True):
        raise ValueError('Expected the archived MVTec-trained VisualAD weights and reverse-transfer protocol')
    return manifest, target, report, old_result, baseline_hash, inputs


def _visa_source_reference(dataset, checkpoint):
    source_receipt = _read(EXPERIMENT / 'zs_region_relation/source/training.json')['inputs']
    relation_receipt = _read(EXPERIMENT / 'zs_structured_residual/relation/selection.json')
    source_hash = source_receipt['source_manifest_sha256']
    holdout = relation_receipt['holdout_classes']
    base_hash = _digest(checkpoint)
    if (source_receipt['checkpoint_sha256'] != base_hash or relation_receipt['source_manifest_sha256'] != source_hash
            or set(holdout) & set(relation_receipt['training_classes'])):
        raise ValueError('Expected the archived VisA VisualAD base, manifest and holdout')
    manifest = _archived_json(EXPERIMENT.parent / 'zero_shot/manifests/source.json', source_hash)
    if dataset == 'mvtec':
        old_path = EXPERIMENT / 'zs_region_relation/mvtec/results.json'
        target_path = EXPERIMENT / 'zs_structured_residual/mvtec/target_manifest.json'
    else:
        folder = 'zs_region_relation_medical' if dataset in MEDICAL else 'zs_region_relation_transfer'
        old_path = EXPERIMENT / folder / dataset / 'results.json'
        target_path = old_path.with_name('target_manifest.json')
    old_result = _read(old_path)
    previous = old_result['inputs']
    if previous['checkpoint_sha256'] != base_hash or previous['source_manifest_sha256'] != source_hash:
        raise ValueError(f'{old_path} was produced with a different source model')
    target = _archived_json(target_path, previous['target_manifest_sha256'])
    modes = {'sample-only': 'image', 'pixel-only': 'pixel'}
    mode = modes.get(previous.get('metrics'), 'joint')
    if mode == 'image':
        # Medical sample-only archives omit the image metric prefix.
        for row in old_result['per_class'].values():
            row['metrics'] = {f'smp_{name}': value for name, value in row['metrics'].items()}
        old_result['means'] = {f'smp_{name}': value for name, value in old_result['means'].items()}
    if mode == 'joint':
        archived_means = {'G': old_result['means']['region_relation']}
        if 'frozen' in old_result['means']:
            archived_means['F'] = old_result['means']['frozen']
        for row in old_result['per_class'].values():
            row['metrics'] = row['metrics']['region_relation']
    else:
        archived_means = {'G': old_result['means']}
    return manifest, target, archived_means, old_result, holdout, base_hash, source_hash, previous, mode, old_path


def _comparison(current, archived_means, previous, groups, candidate, mode='joint'):
    by_class = current['per_class']
    if by_class.keys() != groups.keys() or previous['per_class'].keys() != groups.keys():
        raise ValueError('Result does not cover the archived classes')

    def labels(result):
        return [(row['path'], row['label']) for row in result['diag']]

    for cls, entries in groups.items():
        expected = [(row['img_path'], row['anomaly']) for row in entries]
        if labels(by_class[cls]) != expected or labels(previous['per_class'][cls]) != expected:
            raise ValueError(f'Comparison requires identical images and labels for {cls}')
    maps_match = ({cls: row['map_sha256']['frozen'] == row['map_sha256'][candidate] for cls, row in by_class.items()}
                  if mode != 'image' else {})
    if not all(maps_match.values()):
        raise ValueError('Joint F and G must share the same pixel heatmap')

    f, g = current['means']['frozen'], current['means'][candidate]
    delta = _delta(archived_means['G'], g)
    deltas = {'G_joint_minus_G': delta, 'G_joint_minus_F_joint': _delta(f, g)}
    if 'VisualAD' in archived_means:
        deltas['G_joint_minus_VisualAD'] = _delta(archived_means['VisualAD'], g)
    return {'measured_on_same_target_manifest': True, 'metric_mode': mode,
            'means': {**archived_means, 'F_joint': f, 'G_joint': g}, 'delta_pp': deltas,
            'per_class_G_joint_minus_G_pp': {cls: _delta(previous['per_class'][cls]['metrics'], row['metrics'][candidate])
                                            for cls, row in by_class.items()},
            'pixel_maps_identical_F_joint_G_joint': maps_match if mode != 'image' else None,
            'matches_or_exceeds_G': {key: value >= -1e-8 for key, value in delta.items()
                                    if key in ('smp_auroc', 'smp_ap', 'px_auroc', 'px_ap', 'px_aupro')}}


def _image_results(model, root, groups, candidate):
    from zero_shot.metrics import sample_metrics, summarize
    from zero_shot.saf_boundary import _dataset

    per_class = {}
    for cls, rows in sorted(groups.items()):
        diag = []
        image_rows = [{**row, 'mask_path': ''} for row in rows]
        for row, item in zip(rows, _dataset(model.scorer, root, image_rows)):
            evidence, _, _, _ = model._image_evidence(item['img'].unsqueeze(0))
            diag.append({'path': row['img_path'], 'label': row['anomaly'], 'scores': {
                'frozen': model.reference_score(evidence), candidate: model.adapted_score(evidence)}})
        metrics = {}
        for name in ('frozen', candidate):
            scores = sample_metrics([row['label'] for row in diag], [row['scores'][name] for row in diag])
            metrics[name] = {f'smp_{key}': value for key, value in scores.items()}
        per_class[cls] = {'metrics': metrics, 'diag': diag}
    means = {name: summarize([row['metrics'][name] for row in per_class.values()]) for name in ('frozen', candidate)}
    return {'means': means, 'per_class': per_class}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mvtec_root', required=True, type=Path)
    parser.add_argument('--visa_root', required=True, type=Path)
    parser.add_argument('--target_dataset', choices=TARGETS, default='visa')
    parser.add_argument('--target_root', type=Path, help='Defaults to the data root named by --target_dataset')
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--checkpoint', type=Path, help='Override the path of the recorded source VisualAD weights')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--warmup_epochs', type=int, default=2)
    parser.add_argument('--joint_epochs', type=int, default=4)
    parser.add_argument('--steps_per_epoch', type=int, default=300)
    parser.add_argument('--prepare_only', action='store_true')
    args = parser.parse_args()
    if min(args.warmup_epochs, args.joint_epochs, args.steps_per_epoch) < 1:
        parser.error('Epoch and step counts must be positive')
    mvtec, visa, archive, out = (path.resolve() for path in (args.mvtec_root, args.visa_root, args.archive, args.out))
    dataset = args.target_dataset
    source_name, source = ('mvtec', mvtec) if dataset == 'visa' else ('visa', visa)
    target_default = {'visa': visa, 'mvtec': mvtec}
    target = (args.target_root or target_default.get(dataset, visa.parent / dataset)).resolve()
    if out == archive or out.is_relative_to(archive) or source == target:
        parser.error('Use distinct datasets and an output directory separate from the archived run')
    checkpoint_default = (archive / 'source/visualad/final_model.pth' if source_name == 'mvtec'
                          else EXPERIMENT / 'train_visa_split_stage3_6/final_model.pth')
    checkpoint = (args.checkpoint or checkpoint_default).resolve()
    if not checkpoint.is_file():
        parser.error(f'The frozen {source_name} VisualAD checkpoint is missing: {checkpoint}')

    if source_name == 'mvtec':
        manifest, test, old_report, old_result, base_hash, archive_inputs = _reference(archive, checkpoint)
        for row in old_result['per_class'].values():
            row['metrics'] = row['metrics']['G']
        archived_means, holdout, source_hash, mode = old_report['means'], list(HOLDOUT), archive_inputs['manifest_sha256'], 'joint'
        old_path = archive / 'visa/results.json'
    else:
        manifest, test, archived_means, old_result, holdout, base_hash, source_hash, archive_inputs, mode, old_path = (
            _visa_source_reference(dataset, checkpoint))
    _validate_files(source, manifest['train'] + manifest['val'])
    _groups(source, manifest['train'] + manifest['val'])
    _groups(source, manifest['val'], holdout)
    require_masks = mode != 'image'
    _validate_files(target, test['eval'], require_masks=require_masks)
    if mode == 'pixel':
        groups = {}
        for row in test['eval']:
            groups.setdefault(row['cls_name'], []).append(row)
    else:
        groups = _groups(target, test['eval'], require_masks=require_masks)
    settings = {**SETTINGS, 'warmup_epochs': args.warmup_epochs, 'joint_epochs': args.joint_epochs,
                'steps_per_epoch': args.steps_per_epoch}
    inputs = {'protocol': 'joint_stage3_v1', 'source_dataset': source_name, 'source_root': str(source),
              'source_manifest_sha256': source_hash,
              'visualad_sha256': base_hash, 'holdout_classes': holdout, 'device': args.device,
              'settings': settings}
    out.mkdir(parents=True, exist_ok=True)
    _fixed_json(out / 'inputs.json', inputs)
    print(f'Verified {source_name} weights and {len(test["eval"])} {dataset} test entries', flush=True)
    if args.prepare_only:
        return

    import torch

    from zero_shot.region_relation import CANDIDATE
    from zero_shot.train_joint_stage3 import JointStage3Model, fit

    weights_name = 'joint_stage3.pth'

    def build_model():
        torch.manual_seed(settings['seed'])
        return JointStage3Model(checkpoint, args.device)

    def train(staging):
        model = build_model()
        details = fit(model, source, manifest, holdout, settings)
        model.save(staging / weights_name)
        return details

    run_source = out / 'source'
    hashes = _stage(run_source, inputs, (weights_name,), train)
    result_inputs = {**inputs, 'weights': hashes, 'target_dataset': dataset, 'target_root': str(target),
                     'target_manifest_sha256': archive_inputs['target_manifest_sha256'],
                     'archived_results_sha256': _digest(old_path), 'metric_mode': mode}

    def evaluate(staging):
        model = build_model()
        model.restore(run_source / weights_name)
        if mode == 'image':
            results = _image_results(model, target, groups, CANDIDATE)
        else:
            results = model.evaluate(target, groups, staging, {}, audit_fpr=False)
        if mode == 'pixel':
            metric_keys = archived_means['G'].keys()
            for metrics in (*results['means'].values(), *(m for row in results['per_class'].values()
                                                           for m in row['metrics'].values())):
                for key in metrics.keys() - metric_keys:
                    del metrics[key]
        results['inputs'] = result_inputs
        report = _comparison(results, archived_means, old_result, groups, CANDIDATE, mode)
        _write(staging / 'results.json', results)
        _write(staging / 'comparison.json', report)

    _stage(out / dataset, result_inputs, ('results.json', 'comparison.json'), evaluate)
    print(f'Report: {out / dataset / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
