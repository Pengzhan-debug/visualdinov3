"""Select window and relation weights on VisA, then run a paired cross-domain test."""

from __future__ import annotations

import argparse
from hashlib import sha256
import random
from pathlib import Path
from types import SimpleNamespace

from zero_shot.cross_domain import _evaluate, compare
from zero_shot.gate_sweep import FPRS
from zero_shot.pixel_sweep import IMAGE_WEIGHTS, _assert_fixed_scores, _digest, _read, _write


def _checkpoint_pair(selection_path, manifest_path, manifest_sha, roles=('structured', 'random')):
    selection = _read(selection_path)
    if selection['selected'] != '4x4_structured' or selection['config'].get('structured_negatives') is not True:
        raise ValueError('Expected the source selection of the structured 4x4 checkpoint on this manifest')
    expected = selection['source_manifest_sha256']
    if manifest_sha != expected:
        # Git may translate LF to CRLF in a Windows checkout.
        canonical = manifest_path.read_bytes().replace(b'\r\n', b'\n')
        if sha256(canonical).hexdigest() != expected:
            raise ValueError('The source manifest differs from the relation training manifest')
    holdout = selection['holdout_classes']
    if not holdout or set(holdout) & set(selection['training_classes']):
        raise ValueError('Expected relation-training classes disjoint from the holdout classes')
    paths, hashes = {}, {}
    candidates = {'structured': '4x4_structured', 'random': '4x4'}
    for role in roles:
        candidate = candidates[role]
        row = selection['candidates'][candidate]
        paths[role] = selection_path.parent / row['checkpoint']
        hashes[role + '_sha256'] = _digest(paths[role])
        if hashes[role + '_sha256'] != row['sha256']:
            raise ValueError(f'{role} checkpoint does not match {selection_path}')
    return paths, hashes, holdout


def _evidence_settings(artifact, checkpoint_sha):
    profile = artifact['profile']
    expected = {'clip_checkpoint_sha256': checkpoint_sha, 'restored_ln_post': True,
                'z0_mode': 'sum', 'topk_ratio': 0.01}
    if any(profile.get(key) != value for key, value in expected.items()):
        raise ValueError('The evidence artifact does not match the base evaluation settings')
    if tuple(artifact['model'].get('relation_grids', (4,))) != (4,):
        raise ValueError('Expected a 4x4 relation head')
    return profile


def _restore_head(artifact, device):
    from zero_shot.evidence import PatchRelationHead

    model = PatchRelationHead(**artifact['model'])
    model.load_state_dict(artifact['state_dict'])
    return model.to(device).eval()


def _window_calibration(path, source_root, manifest, structured, provenance, device):
    import torch

    from utils.transforms import get_transform
    from zero_shot.dino_extractor import DINOExtractor
    from zero_shot.manifest import ManifestDataset
    from zero_shot.window_residual import WINDOW_PROFILE, window_logits

    settings = {**provenance, 'window_profile': WINDOW_PROFILE, 'calibration_split': 'train_normal',
                'normals_per_class': 8, 'seed': 42, 'grid_sampling_stride': 4, 'device': device}
    if path.exists():
        saved = _read(path)
        if any(saved.get(key) != value for key, value in settings.items()):
            raise ValueError(f'Window calibration inputs changed for {path}. Use a new source directory.')
        return

    artifact = torch.load(structured, map_location='cpu')
    profile = _evidence_settings(artifact, provenance['checkpoint_sha256'])
    config = artifact['config']
    if config['patch_input'] != 'dino':
        raise ValueError('Window calibration requires a DINO local head')
    train_groups = {}
    for entry in manifest['train']:
        if int(entry['anomaly']) == 0:
            train_groups.setdefault(entry['cls_name'], []).append(entry)
    rng = random.Random(settings['seed'])
    entries = []
    for _, rows in sorted(train_groups.items()):
        rows = sorted(rows, key=lambda row: row['img_path'])
        entries.extend(rng.sample(rows, min(len(rows), settings['normals_per_class'])))
    if not entries:
        raise ValueError('Window calibration needs normal VisA training images')
    size = profile['image_size']
    preprocess, _ = get_transform(SimpleNamespace(image_size=size), mask_nearest=True)
    dino = DINOExtractor(layers=profile['layers'], device=device)
    model = _restore_head(artifact, device)
    indices = [profile['layers'].index(layer) for layer in config['patch_layers']]
    stride = settings['grid_sampling_stride']
    dataset = ManifestDataset(str(source_root), entries, None, None)
    samples = [window_logits(item['img'], preprocess, dino, model, indices, (size, size))[::stride, ::stride]
               for item in dataset]
    values = torch.stack(samples)
    if not torch.isfinite(values).all():
        raise RuntimeError('Non-finite source window logits')
    _write(path, {**settings, 'evidence_profile': profile, 'normal_images': len(entries),
                  'normal_paths': [row['img_path'] for row in entries],
                  'statistics': {'mean': values.mean().item(),
                                 'std': values.std(unbiased=False).clamp_min(1e-3).item()}})


def _pick(rows, default, key, improvement, guardrails):
    baseline = next(row['mean'] for row in rows if row[key] == default)
    for row in rows:
        row['qualifies'] = (row['mean'][improvement] > baseline[improvement]
                            and all(row['mean'][metric] >= baseline[metric] for metric in guardrails))
    return max((row for row in rows if row['qualifies']),
               key=lambda row: (row['mean'][improvement], *(row['mean'][metric] for metric in guardrails),
                                -abs(row[key] - default)),
               default={key: default})[key]


def _window_options(beta, path):
    if not beta:
        return {}
    return {'window_weight': beta, 'window_calibration': str(path), 'matched_fpr': FPRS,
            'matched_fpr_reference': 'ungated'}


def _select_window(out, common, signatures, calibration):
    baseline = _evaluate(out / 'global', common, {}, signatures)
    rows = [{'beta': 0.0, 'mean': baseline['mean']}]
    for beta in (0.25, 0.50):
        result = _evaluate(out / f'window_{beta:g}', common, _window_options(beta, calibration),
                           {**signatures, 'window_calibration_sha256': _digest(calibration)})
        _assert_fixed_scores(baseline, result)
        rows.append({'beta': beta, 'mean': result['mean'],
                     'operating_points': result['matched_fpr_audit']['operating_points']})
    beta = _pick(rows, 0.0, 'beta', 'px_auroc', ('px_ap', 'px_aupro'))
    _write(out / 'selection.json', {'inputs': signatures, 'window_calibration_sha256': _digest(calibration),
                                    'selected_beta': beta, 'split': 'val', 'candidates': rows})
    print(f'VisA selected window beta={beta:g}', flush=True)
    return beta


def _select_relation(path, source_root, manifest, paths, holdout, provenance, device):
    settings = {**provenance, 'holdout_classes': holdout, 'split': 'val', 'device': device}
    if path.exists():
        saved = _read(path)
        if saved['inputs'] != settings:
            raise ValueError(f'Relation selection inputs changed for {path}. Use a new source directory.')
        return saved['selected_alpha']

    import torch

    from utils.transforms import get_transform
    from zero_shot.dino_extractor import DINOExtractor
    from zero_shot.evidence import pool_relation_regions, standardize
    from zero_shot.manifest import ManifestDataset
    from zero_shot.metrics import sample_metrics

    artifacts = {name: torch.load(file, map_location='cpu') for name, file in paths.items()}
    primary, alternate = artifacts['structured'], artifacts['random']
    profile = _evidence_settings(primary, provenance['checkpoint_sha256'])
    if any(primary[key] != alternate[key] for key in ('profile', 'model', 'relation_training')):
        raise ValueError('Expected the random and structured checkpoints from the same relation fold')
    models = {name: _restore_head(artifact, device) for name, artifact in artifacts.items()}
    transform, _ = get_transform(SimpleNamespace(image_size=profile['image_size']), mask_nearest=True)
    dino = DINOExtractor(layers=(profile['layers'][-1],), device=device)
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    per_class = {alpha: {} for alpha in alphas}
    with torch.no_grad():
        for cls in holdout:
            entries = [row for row in manifest['val'] if row['cls_name'] == cls]
            labels = [int(row['anomaly']) for row in entries]
            if set(labels) != {0, 1}:
                raise ValueError(f'Held-out class {cls} needs both labels')
            logits = {name: [] for name in models}
            for item in ManifestDataset(str(source_root), entries, transform, None):
                regions = pool_relation_regions(dino.extract(item['img'].unsqueeze(0))[-1])
                for name, model in models.items():
                    raw = model.relation_score(regions).item()
                    logits[name].append(standardize(raw, artifacts[name]['calibration']['relation']))
            for alpha in alphas:
                blend = [alpha * structured + (1 - alpha) * random_score
                         for structured, random_score in zip(logits['structured'], logits['random'])]
                per_class[alpha][cls] = {'n': len(entries), **sample_metrics(labels, blend)}

    candidates = [{'alpha': alpha, 'per_class': classes,
                   'mean': {metric: sum(row[metric] for row in classes.values()) / len(classes)
                            for metric in ('auroc', 'ap', 'f1')}}
                  for alpha, classes in per_class.items()]
    alpha = _pick(candidates, 1.0, 'alpha', 'auroc', ('ap',))
    _write(path, {'inputs': settings, 'selected_alpha': alpha, 'candidates': candidates})
    print(f'VisA selected structured relation alpha={alpha:g}', flush=True)
    return alpha


def _target_report(out, common, signatures, paths, alpha, beta, calibration):
    baseline = _evaluate(out / 'baseline', common, {}, signatures)
    report = {'selected_alpha': alpha, 'selected_beta': beta, 'baseline': baseline['mean'], 'variants': {}}
    window_options = _window_options(beta, calibration)
    window_data = {'window_calibration_sha256': _digest(calibration)} if window_options else {}
    relation_options = {}
    if alpha is not None and alpha < 1.0:
        relation_options = {'relation_mix': alpha, 'alternate_evidence_ckpt': str(paths['random'])}

    def run(name, options, extra_signatures, *, frozen_pixels=False):
        result = _evaluate(out / name, common, options, {**signatures, **extra_signatures})
        row = {'mean': result['mean'], 'delta_pp': compare(baseline, result, frozen_pixels=frozen_pixels)}
        if 'matched_fpr_audit' in result:
            row['matched_fpr_audit'] = result['matched_fpr_audit']
        report['variants'][name] = row
        return result

    final = 'baseline'
    if window_options:
        window = run('window', window_options, window_data)
        _assert_fixed_scores(baseline, window)
        final = 'window'
    if relation_options:
        relation = run('relation', relation_options, {}, frozen_pixels=True)
        final = 'relation'
    if window_options and relation_options:
        combined = run('combined', {**window_options, **relation_options}, window_data)
        _assert_fixed_scores(relation, combined)
        compare(window, combined, frozen_pixels=True)
        final = 'combined'

    if alpha is not None:
        mean = baseline['mean'] if final == 'baseline' else report['variants'][final]['mean']
        report['final_variant'] = final
        report['passed'] = (mean['smp_auroc'] > baseline['mean']['smp_auroc']
                            and mean['px_auroc'] > baseline['mean']['px_auroc']
                            and all(mean[key] >= baseline['mean'][key] for key in ('px_ap', 'px_aupro')))
    _write(out / 'comparison.json', report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--relation_selection', required=True, type=Path)
    p.add_argument('--source_root', required=True, type=Path)
    p.add_argument('--source_manifest', required=True, type=Path)
    p.add_argument('--source_out', required=True, type=Path, help='Output directory shared across target domains')
    p.add_argument('--target_root', type=Path)
    p.add_argument('--target_manifest', type=Path, help='Existing target manifest with an eval split')
    p.add_argument('--out', type=Path)
    p.add_argument('--source_only', action='store_true')
    p.add_argument('--window_only', action='store_true')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    if not a.source_only and (not a.target_root or not a.out):
        p.error('--target_root and --out are required for cross-domain evaluation')
    if not a.source_root.is_dir() or (not a.source_only and (
            not a.target_root.is_dir() or a.source_root == a.target_root or a.source_out == a.out)):
        p.error('Use an existing source root, a distinct target root and a separate target output directory')

    manifest = _read(a.source_manifest)
    if manifest.get('source') is not True or not manifest.get('train') or not manifest.get('val'):
        p.error('Expected a source manifest with train and val splits')
    if {row['img_path'] for row in manifest['train']} & {row['img_path'] for row in manifest['val']}:
        p.error('Source train and val image paths must be disjoint')
    manifest_sha = _digest(a.source_manifest)
    paths, hashes, holdout = _checkpoint_pair(a.relation_selection, a.source_manifest, manifest_sha)
    checkpoint_sha = _digest(a.checkpoint)
    source_data = {'source_root': str(a.source_root), 'source_manifest_sha256': manifest_sha,
                   'checkpoint_sha256': checkpoint_sha, 'evidence_sha256': hashes['structured_sha256']}
    common = {'checkpoint': str(a.checkpoint), 'evidence_ckpt': str(paths['structured']),
              'variant': 'a1', 'propagation': 'replace', 'image_score': 'evidence', **IMAGE_WEIGHTS,
              'pixel_weight': 0.5, 'device': a.device, 'pro_mode': 'visualad', 'map_digest': True}
    a.source_out.mkdir(parents=True, exist_ok=True)
    calibration = a.source_out / 'window_calibration.json'
    _window_calibration(calibration, a.source_root, manifest, paths['structured'], source_data, a.device)
    beta = _select_window(a.source_out / 'window', {**common, 'target_root': str(a.source_root),
                          'manifest': str(a.source_manifest), 'split': 'val'}, source_data, calibration)
    alpha = None
    if not a.window_only:
        relation_data = {**source_data, **hashes, 'relation_selection_sha256': _digest(a.relation_selection)}
        alpha = _select_relation(a.source_out / 'relation_selection.json', a.source_root, manifest,
                                 paths, holdout, relation_data, a.device)
    if a.source_only:
        return

    a.out.mkdir(parents=True, exist_ok=True)
    if a.target_manifest is None:
        from zero_shot.manifest import build_target_manifest

        a.target_manifest = a.out / 'target_manifest.json'
        build_target_manifest(a.target_root, a.target_manifest)
    target = _read(a.target_manifest)
    if target.get('source') or not target.get('eval'):
        p.error('Expected a target manifest with a nonempty eval split')
    for row in target['eval']:
        if int(row['anomaly']) and (not row.get('mask_path') or not (a.target_root / row['mask_path']).is_file()):
            p.error(f'The paired image/pixel evaluation needs a mask for {row["img_path"]}')
    target_data = {'manifest_sha256': _digest(a.target_manifest), 'checkpoint_sha256': checkpoint_sha, **hashes}
    _target_report(a.out, {**common, 'target_root': str(a.target_root), 'manifest': str(a.target_manifest)},
                   target_data, paths, alpha, beta, calibration)
    print(f'Cross-domain paired results -> {a.out / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
