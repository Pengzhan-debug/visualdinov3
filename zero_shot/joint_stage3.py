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
V2_SETTINGS = dict(hard_weight=3., local_rank_weight=0.5, g_start_epoch=4, decay_epoch=5,
                   late_lr=1e-4, pool_per_label=24, hard_count=8)
GUIDANCE = {'v5': 'matched', 'v5_proto': 'prototype', 'v5_shuffle': 'shuffled'}
V6 = ('v6_a', 'v6_b', 'v6_c', 'v6_bc')
V8 = ('v8_0', 'v8_a', 'v8_b')
WEIGHTS = 'joint_stage3.pth'


def _joint_reference(directory, inputs, dataset, target_hash, mode, *, require_weights):
    """Verify the requested joint protocol, source and matching target evaluation."""
    source = _read(directory / 'source/receipt.json')
    expected = source['inputs']
    fields = ('protocol', 'source_dataset', 'source_manifest_sha256', 'visualad_sha256', 'holdout_classes', 'settings')
    if any(expected[k] != inputs[k] for k in fields):
        raise ValueError(f'Source or training configuration mismatch in {directory}')
    path = directory / 'source' / WEIGHTS
    if require_weights and (not path.is_file() or _digest(path) != source['files'][WEIGHTS]):
        raise ValueError(f'Expected the original GPU checkpoint with its recorded hash: {path}')
    run = directory / dataset
    receipt = _read(run / 'receipt.json')
    info = receipt['inputs']
    if (any(info[k] != value for k, value in expected.items()) or info['weights'] != source['files']
            or info['target_dataset'] != dataset or info['target_manifest_sha256'] != target_hash
            or info['metric_mode'] != mode):
        raise ValueError(f'Target or checkpoint mismatch in {run}')
    digest = receipt['files']['results.json']
    results = _archived_json(run / 'results.json', digest)
    if results['inputs'] != info:
        raise ValueError(f'Results do not match the receipt in {run}')
    return source, results, digest


def _compare_v1(report, current, reference, candidate):
    for name, key in (('F', 'frozen'), ('G', candidate)):
        before = reference['means'][key]
        report['means'][name + '_v1'] = before
        report['delta_pp'][f'{name}_joint_minus_{name}_v1'] = _delta(before, current['means'][key])
    per_class = {}
    if current['per_class'].keys() != reference['per_class'].keys():
        raise ValueError('V1 and candidate must cover the same classes')
    for cls, row in current['per_class'].items():
        old = reference['per_class'][cls]
        if ([(r['path'], r['label']) for r in old['diag']] !=
                [(r['path'], r['label']) for r in row['diag']]):
            raise ValueError(f'V1 image or label mismatch for {cls}')
        per_class[cls] = _delta(old['metrics'][candidate], row['metrics'][candidate])
    report['per_class_G_joint_minus_G_v1_pp'] = per_class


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
    parser.add_argument('--variant', choices=('v1', 'recalibrated', 'v2', 'v2_warmup', 'v2_dual', 'v3',
                                              'v3_bypass', 'v4', *GUIDANCE, *V6, 'v7_cross', *V8), default='v2_dual',
                        help='Default: verified V2-F with warmup image and final pixel calibration')
    parser.add_argument('--v3_root', type=Path, default=EXPERIMENT / 'zs_joint_stage3_v3')
    parser.add_argument('--warmup_root', type=Path, default=EXPERIMENT / 'zs_joint_stage3_v2_warmup')
    parser.add_argument('--v2_root', type=Path, default=EXPERIMENT / 'zs_joint_stage3_v2')
    parser.add_argument('--v1_root', type=Path, default=EXPERIMENT / 'zs_joint_stage3')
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
    v1_dir = args.v1_root.resolve() / f'{source_name}_source'
    warmup = args.variant == 'v2_warmup'
    bypass = args.variant == 'v3_bypass'
    split_image = bypass or args.variant == 'v4'
    guided = args.variant in GUIDANCE
    v6 = args.variant in V6
    cross = args.variant == 'v7_cross'
    v8 = args.variant in V8
    dual = v8 or cross or v6 or guided or split_image or args.variant in ('v2_dual', 'v3')
    v3_dir = args.v3_root.resolve() / f'{source_name}_source'
    if split_image and out.is_relative_to(args.v3_root.resolve()):
        parser.error('Use a separate output directory outside the V3 archive')
    reuse = warmup or args.variant in ('v2_dual', 'v8_0')
    v2_dir = args.v2_root.resolve() / f'{source_name}_source'
    if (warmup or dual) and out.is_relative_to(args.v2_root.resolve()):
        parser.error('Use a separate output directory outside the V2 archive')
    if dual and out.is_relative_to(args.warmup_root.resolve()):
        parser.error('Use a separate output directory outside the warmup archive')
    if args.variant != 'v1' and (out == args.v1_root.resolve() or out.is_relative_to(args.v1_root.resolve())):
        parser.error('Choose a separate output directory outside the V1 archive')
    if args.variant != 'v1' and (args.warmup_epochs, args.joint_epochs, args.steps_per_epoch) != (2, 4, 300):
        parser.error('The V1 comparison uses the fixed 2+4 epoch, 300 steps/epoch schedule')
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
    if not reuse:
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
    if args.variant != 'v1':
        v1_source, v1_results, v1_digest = _joint_reference(
            v1_dir, inputs, dataset, archive_inputs['target_manifest_sha256'], mode,
            require_weights=args.variant == 'recalibrated')
        if args.variant == 'recalibrated':
            inputs.update(protocol='joint_stage3_v1_recalibrated', original_weights=v1_source['files'],
                          calibration_paths=v1_source['details']['calibration_paths'])
        else:
            inputs['protocol'] = 'joint_stage3_v2'
            settings.update(V2_SETTINGS)
    if warmup or dual:
        v2_source, final, final_digest = _joint_reference(
            v2_dir, inputs, dataset, archive_inputs['target_manifest_sha256'], mode, require_weights=reuse)
        if final['inputs']['v1_results_sha256'] != v1_digest:
            raise ValueError('V2 was measured against another V1 reference')
    if warmup:
        stats = v2_source['details']['before_recalibration']
        inputs.update(protocol='joint_stage3_v2_warmup_stats', calibration_snapshot=stats,
                      original_weights=v2_source['files'])
    if dual:
        from zero_shot import dual_stage3
        early_dir = args.warmup_root.resolve() / f'{source_name}_source' / dataset
        digest = _read(early_dir / 'receipt.json')['files']['results.json']
        early = _archived_json(early_dir / 'results.json', digest)
        ref = early['inputs']
        if (ref['protocol'] != 'joint_stage3_v2_warmup_stats' or ref['weights'] != v2_source['files']
                or ref['v2_results_sha256'] != final_digest or ref['target_dataset'] != dataset
                or ref['calibration_snapshot'] != v2_source['details']['before_recalibration']):
            raise ValueError('Expected warmup F scores for the same V2 checkpoint and target')
        inputs.update(protocol='joint_stage3_' + args.variant, image_epoch=2, pixel_epoch=6)
        if v8:
            inputs.update(audit_per_class_label=8, audit_version=1)
        if reuse:
            stats = dual_stage3.dual_stats(v2_source['details'])
            inputs.update(calibration_snapshot=stats, original_weights=v2_source['files'])
        elif v8:
            settings.update(aug_weight=0.1, cf_weight=0.1 if args.variant == 'v8_b' else 0.)
            inputs.update(train_g=True, deploy_g=False)
        elif cross:
            settings.update(cross_attention='saf_to_dino', cross_window=5, cross_heads=4,
                            cross_dim=32, gamma_init=0.)
            inputs.update(train_g=True, deploy_g=False)
        elif v6:
            settings.update(private_head=args.variant in ('v6_b', 'v6_bc'), probe_interval=10,
                            attention_weight=0.05 if args.variant in ('v6_c', 'v6_bc') else 0.)
            inputs.update(train_g=True, deploy_g=False)
        elif guided:
            settings.update(guidance_mode=GUIDANCE[args.variant], guidance_margin=0.2, guidance_weight=0.1)
            inputs.update(train_g=True, deploy_g=False)
        else:
            for key in ('g_start_epoch', 'pool_per_label', 'hard_count', 'projection_lr'):
                settings.pop(key)
            settings.update(adapter_width=16, use_g=False)
    if split_image:
        v3_source, v3_results, v3_digest = _joint_reference(
            v3_dir, {**inputs, 'protocol': 'joint_stage3_v3'}, dataset,
            archive_inputs['target_manifest_sha256'], mode, require_weights=bypass)
        if (v3_results['inputs']['v2_results_sha256'] != final_digest
                or v3_results['inputs']['warmup_results_sha256'] != digest
                or v3_source['details']['calibration_paths'] != v2_source['details']['calibration_paths']):
            raise ValueError('V3 reference uses a different control or source calibration set')
        inputs.update(image_path='pre_adapter', pixel_path='adapted')
        if bypass:
            inputs.update(original_weights=v3_source['files'], patch_epoch=6,
                          calibration_paths=v3_source['details']['calibration_paths'])
    out.mkdir(parents=True, exist_ok=True)
    _fixed_json(out / 'inputs.json', inputs)
    print(f'Verified {source_name} weights and {len(test["eval"])} {dataset} test entries', flush=True)
    if args.prepare_only:
        return

    import torch

    from zero_shot.region_relation import CANDIDATE
    from zero_shot.train_joint_stage3 import JointStage3Model, fit, recalibrate

    def build_model(*, training=False):
        torch.manual_seed(settings['seed'])
        if dual:
            return JointStage3Model(checkpoint, args.device, adapter_width=settings.get('adapter_width', 0),
                                    use_g=(guided or v6 or cross or v8) and training, cross=cross, split_image=split_image,
                                    private_head=settings.get('private_head', False))
        return JointStage3Model(checkpoint, args.device)

    def train(staging):
        model = build_model(training=True)
        if bypass:
            model.restore(v3_dir / 'source' / WEIGHTS, bypass_v3=True)
            original = v3_source['details']['deployed']
            if model.calibration != original['calibration'] or model.structure_stats != original['structure_stats']:
                raise ValueError('V3 calibration does not match its receipt')
            details = recalibrate(model, source, manifest, holdout, settings, inputs['calibration_paths'])
            model.calibration = {**original['calibration'], 'patch': details['calibration']['patch']}
            model.structure_stats = original['structure_stats']
            details['deployed'] = {'calibration': model.calibration, 'structure_stats': model.structure_stats}
            model.save(staging / WEIGHTS)
            return details
        if args.variant == 'recalibrated':
            model.restore(v1_dir / 'source' / WEIGHTS)
            details = recalibrate(model, source, manifest, holdout, settings, inputs['calibration_paths'])
        else:
            details = fit(model, source, manifest, holdout, settings)
        if dual:
            if details['calibration_paths'] != v2_source['details']['calibration_paths']:
                raise ValueError('Dual calibration must use the same reserved source normals as V2')
            details['deployed'] = dual_stage3.dual_stats(details)
            model.calibration = details['deployed']['calibration']
            model.structure_stats = details['deployed']['structure_stats']
        if guided or v6 or cross or v8:
            # Match the archived V2 training schedule, export F only.
            model.components = ('head', 'evidence')
        model.save(staging / WEIGHTS)
        return details

    run_source = (v2_dir if reuse else out) / 'source'
    hashes = v2_source['files'] if reuse else _stage(run_source, inputs, (WEIGHTS,), train)
    result_inputs = {**inputs, 'weights': hashes, 'target_dataset': dataset, 'target_root': str(target),
                     'target_manifest_sha256': archive_inputs['target_manifest_sha256'],
                     'archived_results_sha256': _digest(old_path), 'metric_mode': mode}
    if args.variant != 'v1':
        result_inputs['v1_results_sha256'] = v1_digest
    if warmup or dual:
        result_inputs['v2_results_sha256'] = final_digest
    if dual:
        result_inputs['warmup_results_sha256'] = digest
    if split_image:
        result_inputs['v3_results_sha256'] = v3_digest

    def evaluate(staging):
        model = build_model()
        model.restore(run_source / WEIGHTS)
        if reuse:
            for key in ('calibration', 'structure_stats'):
                if getattr(model, key) != v2_source['details'][key]:
                    raise ValueError(f'V2 model and receipt disagree on {key}')
                setattr(model, key, stats[key])
        if dual:
            if v8:
                from zero_shot.intervention_audit import audit
                diagnostic = audit(model, target, groups, mode, settings, inputs['audit_per_class_label'])
                _write(staging / 'audit.json', diagnostic)
                if args.variant == 'v8_0':
                    return
            original_patch = v3_source['details']['deployed']['calibration']['patch'] if bypass else None
            results = dual_stage3.evaluate(model, target, groups, staging, mode, original_patch=original_patch)
            results['inputs'] = result_inputs
            report = dual_stage3.comparison(results, early, final, archived_means['G'], groups, args.variant)
            if split_image:
                dual_stage3.compare_v3(report, results, v3_results, bypass)
            _write(staging / 'results.json', results)
            _write(staging / 'comparison.json', report)
            return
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
        if args.variant != 'v1':
            report['variant'] = args.variant
            _compare_v1(report, results, v1_results, CANDIDATE)
        if warmup:
            from zero_shot.calibration_study import compare
            report['calibration_study'] = compare(results, final, CANDIDATE)
        _write(staging / 'results.json', results)
        _write(staging / 'comparison.json', report)

    files = () if args.variant == 'v8_0' else ('results.json', 'comparison.json')
    if v8:
        files += ('audit.json',)
    _stage(out / dataset, result_inputs, files, evaluate)
    print(f'Reports: {out / dataset} {files}', flush=True)


if __name__ == '__main__':
    main()
