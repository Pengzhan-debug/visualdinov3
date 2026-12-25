"""Jointly fit the deployed F/G architecture from a frozen VisualAD checkpoint."""

from copy import copy, deepcopy
import random

import torch
from torch import nn

from zero_shot.correction import focal_dice_loss
from zero_shot.cross_evidence import CrossEvidenceHead, cross_inputs
from zero_shot.dino_extractor import DINOExtractor
from zero_shot.evidence import PatchRelationHead, patch_score, resize_logits, standardize
from zero_shot.region_relation import RegionRelationModel, region_clues
from zero_shot.saf_boundary import _dataset, _load, _paired_datasets, _sample_pairs
from zero_shot.saf_full_model import fused_image_score
from zero_shot.shared_evidence import SharedEvidenceHead, TaskAdapterHead, propagate_base_map
from zero_shot.structural_map import STRUCTURE_OPERATIONS, StructuralMapHead, structure_edit
from zero_shot.task_supervision import PrivateEvidenceHead, probe_gradients, region_losses, summarize_probes
from zero_shot.train_evidence import _pixel_loss, _rank, _training_split
from zero_shot.train_region_relation import _pairs, _source_pools
from zero_shot.train_saf_full_model import image_rank_loss, small_region_loss
from zero_shot.train_shared_evidence import _background_term, _photometric_view


class JointStage3Model(RegionRelationModel):
    """Use the existing F/G inference with randomly initialized task heads."""

    def __init__(self, checkpoint, device, *, adapter_width=0, use_g=True, split_image=False, private_head=False, cross=False):
        if split_image and (not adapter_width or use_g):
            raise ValueError('Split scoring requires an F-only adapter model')
        self.split_image = split_image
        self.scorer = _load(checkpoint, device)
        self.arms = {'frozen': self.scorer.layer_transforms}
        self.config = {'patch_layers': [12, 18], 'patch_ratio': 0.01}
        self.dino = DINOExtractor(layers=self.scorer.features_list, device=device)
        self.evidence = PatchRelationHead(patch_dim=1024, layer_count=2)
        stems = self.evidence.local_heads, StructuralMapHead([12, 18])
        if private_head and adapter_width:
            raise ValueError('Private channels and V3 adapters are separate studies')
        head = PrivateEvidenceHead if private_head else SharedEvidenceHead
        if cross:
            if private_head or adapter_width:
                raise ValueError('V7 requires the V2 shared projection')
            self.head = CrossEvidenceHead(*stems, self.scorer.feature_dim).to(device)
        else:
            self.head = (TaskAdapterHead(*stems, adapter_width) if adapter_width else head(*stems)).to(device)
        # The deployed local output lives entirely in the shared projection.
        self.evidence.local_heads = nn.ModuleList()
        self.evidence.to(device)
        self.components = ('head', 'evidence')
        if use_g:
            self._init_clue_projection()
            self.components += ('clue_projection',)

    def paired_inputs(self, image):
        if isinstance(self.head, CrossEvidenceHead):
            return cross_inputs(self, image)
        return self._dino_inputs(image), next(self._z0(image, self.arms))

    def view_inputs(self, image):
        if isinstance(self.head, CrossEvidenceHead):
            return cross_inputs(self, image)[0]
        return self._dino_inputs(image)

    def task_outputs(self, features):
        if isinstance(self.head, PrivateEvidenceHead):
            return self.head(features, with_image=True)
        if self.split_image:
            return self.head(features, split_image=True)
        local, structure = self.head(features)
        return local, structure, local

    @torch.no_grad()
    def f_output(self, image, *, pixels, original_patch=None):
        (feats, features, regions), (_, z0, topk) = self.paired_inputs(image)
        local, structure, image_local = self.task_outputs(features)
        peak = float(patch_score(image_local, self.config['patch_ratio'])[0])
        patch = standardize(peak, self.calibration['patch'])
        relation = standardize(float(self.evidence.relation_score(regions)[0]), self.calibration['relation'])
        score = fused_image_score(topk, self.calibration['z0'], patch, relation)
        amap = self.pixel_map_from_propagated((local, structure), propagate_base_map(z0, feats[-1])).numpy() if pixels else None
        if original_patch is not None:
            raw = fused_image_score(topk, self.calibration['z0'], standardize(peak, original_patch), relation)
            return score, amap, raw
        return score, amap

    def save(self, path):
        state = {name: {key: value.detach().cpu() for key, value in getattr(self, name).state_dict().items()}
                 for name in self.components}
        torch.save({**state, 'calibration': self.calibration, 'structure_stats': self.structure_stats,
                    'split_image': self.split_image}, path)

    def restore(self, path, *, bypass_v3=False):
        saved = torch.load(path, map_location='cpu')
        if saved.get('split_image', False) != self.split_image and not (bypass_v3 and self.split_image):
            raise ValueError('Checkpoint image scoring path mismatch')
        for name in self.components:
            getattr(self, name).load_state_dict(saved[name])
            getattr(self, name).requires_grad_(False).eval()
        self.calibration = saved['calibration']
        self.structure_stats = saved['structure_stats']


@torch.no_grad()
def _calibrate(model, root, entries):
    samples = {key: [] for key in ('z0', 'patch', 'pixel', 'relation', 'structure')}
    for item in _dataset(model.scorer, root, entries):
        image = item['img'].unsqueeze(0)
        (_, features, tokens), (_, z0, score) = model.paired_inputs(image)
        local, structure, image_local = model.task_outputs(features)
        samples['z0'].append(torch.tensor([score]))
        samples['patch'].append(patch_score(image_local, model.config['patch_ratio']).cpu())
        samples['pixel'].append(local.flatten().cpu())
        samples['relation'].append(model.evidence.relation_score(tokens).cpu())
        samples['structure'].append(resize_logits(structure, z0.shape)[0, 0, ::4, ::4].flatten().cpu())
    stats = {}
    for key, chunks in samples.items():
        values = torch.cat(chunks)
        if not torch.isfinite(values).all():
            raise ValueError(f'Non-finite source calibration for {key}')
        stats[key] = {'mean': values.mean().item(), 'std': values.std(unbiased=False).clamp_min(1e-3).item()}
    model.structure_stats = {'pixel': stats.pop('structure')}
    model.calibration = stats


def recalibrate(model, root, manifest, holdout, settings, expected_paths):
    """Use exactly the reserved source normals, without updating any learned weights."""
    _, normals = _training_split(manifest, set(holdout), settings['calibration_per_class'],
                                 random.Random(settings['seed']))
    paths = [row['img_path'] for row in normals]
    if not paths or paths != expected_paths or any(int(row['anomaly']) for row in normals):
        raise ValueError('Source calibration split differs from the saved training run')
    for name in model.components:
        getattr(model, name).requires_grad_(False).eval()
    before = {'calibration': model.calibration, 'structure_stats': model.structure_stats}
    _calibrate(model, root, normals)
    return {'calibration_paths': paths, 'before_recalibration': before,
            'calibration': model.calibration, 'structure_stats': model.structure_stats}


@torch.no_grad()
def _hard_threshold(model, root, normals):
    values = [next(model._z0(item['img'].unsqueeze(0), model.arms))[1][::4, ::4].flatten()
              for item in _dataset(model.scorer, root, normals)]
    threshold = torch.quantile(torch.cat(values), 0.99)
    if not torch.isfinite(threshold):
        raise ValueError('Invalid source hard-pixel threshold')
    return float(threshold)


def _joint_losses(model, relation_reader, images, masks, outputs, image_local, tokens, relation, donors, settings, view_rng,
                  *, base=None, background_teacher=None, g_batch=None):
    local, structure = outputs
    calibration = model.calibration
    structure_stats = model.structure_stats['pixel']
    with torch.no_grad():
        if base is None:
            base = [next(model._z0(image.unsqueeze(0), model.arms)) for image in images]
        propagated = [propagate_base_map(z0, donor) for (_, z0, _), donor in zip(base, donors)]
        topk = local.new_tensor([score for _, _, score in base])

    patch = standardize(patch_score(image_local, model.config['patch_ratio']), calibration['patch'])
    f_score = fused_image_score(topk, calibration['z0'], patch, standardize(relation, calibration['relation']))
    rank_options = {'margin': settings['image_margin'], 'keep_fraction': settings['keep_teacher_gap']}
    f_rank, f_anchor = image_rank_loss(f_score, standardize(topk, calibration['z0']), **rank_options)

    extra = {'f_rank': f_rank, 'f_anchor': f_anchor}
    if g_batch is not None:
        reader, samples = g_batch
        reference, features = zip(*samples)
        g_score = reader.training_scores(features)
        extra['g_rank'], extra['g_anchor'] = image_rank_loss(g_score, g_score.new_tensor(reference), **rank_options)
    elif 'hard_weight' not in settings:  # V1 uses the current minibatch and relation weights.
        clues = torch.cat([region_clues(l[None], s[None], z0, calibration, structure_stats)
                           for l, s, (_, z0, _) in zip(local.detach(), structure.detach(), base)])
        relation_reader.load_state_dict(model.evidence.state_dict())
        g_relation = relation_reader.relation_score(tokens, token_residual=model.clue_projection(clues))
        g_score = fused_image_score(topk, calibration['z0'], patch.detach(), standardize(g_relation, calibration['relation']))
        extra['g_rank'], extra['g_anchor'] = image_rank_loss(g_score, f_score.detach(), **rank_options)
    maps = torch.stack([model.pixel_map_from_propagated((l[None], s[None]), amap)
                        for l, s, amap in zip(local, structure, propagated)])
    small = small_region_loss(maps, masks, margin=settings['region_margin'],
                              background_fraction=settings['background_fraction']).to(local)
    terms = []
    teacher = background_teacher if background_teacher is not None else outputs
    for i in range(len(images) if background_teacher is not None else 1):
        view = _photometric_view(images[i], settings['photometric_span'], view_rng)
        _, view_features, _ = model.view_inputs(view.unsqueeze(0))
        for after, before, stats in zip(model.head(view_features), teacher, (calibration['pixel'], structure_stats)):
            terms.append(_background_term(after, before[i:i+1].detach(), masks[i], stats))
    return {**extra, 'small_region': small, 'background_consistency': torch.stack(terms).mean()}


def fit(model, root, manifest, holdout, settings):
    seed = settings['seed']
    intervention_rng = random.Random(seed + 8)
    split_rng, pair_rng, edit_rng, view_rng = (random.Random(seed + offset) for offset in range(4))
    pairs, normals = _training_split(manifest, set(holdout), settings['calibration_per_class'], split_rng)
    groups = {cls: normal + anomaly for cls, (normal, anomaly) in pairs.items()}
    datasets = _paired_datasets(model.scorer, root, groups)
    classes = sorted(datasets)
    use_g = 'clue_projection' in model.components
    relation_reader = deepcopy(model.evidence).requires_grad_(False).eval() if use_g else None
    v2 = 'hard_weight' in settings
    if v2:
        threshold = _hard_threshold(model, root, normals)
        pool_rng, hard_rng = random.Random(seed + 4), random.Random(seed + 5)
        # Share the trainable projection only. Pool entries contain detached CPU features.
        reader = copy(model)
        reader.evidence = relation_reader
        reader.head = deepcopy(model.head).requires_grad_(False).eval()
    param_groups = [
        {'params': model.head.parameters(), 'lr': settings['head_lr']},
        {'params': model.evidence.parameters(), 'lr': settings['relation_lr']},
    ]
    if use_g:
        param_groups.append({'params': model.clue_projection.parameters(), 'lr': settings['projection_lr']})
    guidance = None
    if 'guidance_mode' in settings:
        from zero_shot.anchor_guidance import AnchorGuidance
        anchor_rng = random.Random(seed + 6)
        # Construct on CPU without advancing the original training RNG.
        with torch.random.fork_rng(devices=[]):
            guidance = AnchorGuidance(model.scorer, model.head, model.config['patch_layers'],
                                      settings['guidance_mode'], settings['guidance_margin'])
        guidance.to(model.head.projections[0].weight)
        param_groups.append({'params': guidance.parameters(), 'lr': settings['head_lr']})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    history = []
    for epoch in range(settings['warmup_epochs'] + settings['joint_epochs']):
        joint = epoch >= settings['warmup_epochs']
        g_active = use_g and (epoch + 1 >= settings['g_start_epoch'] if v2 else joint)
        if v2 and epoch + 1 == settings['decay_epoch']:
            for group in optimizer.param_groups[:2]:
                group['lr'] = settings['late_lr']
            if guidance is not None:
                optimizer.param_groups[-1]['lr'] = settings['late_lr']
        if epoch == settings['warmup_epochs']:
            model.head.eval()
            model.evidence.eval()
            _calibrate(model, root, normals)
        if v2 and joint:
            reader.head.load_state_dict(model.head.state_dict())
            if g_active:
                reader.calibration, reader.structure_stats = model.calibration, model.structure_stats
                relation_reader.load_state_dict(model.evidence.state_dict())
                pools = _source_pools(reader, datasets, {}, settings, pool_rng)
        model.head.train()
        model.evidence.train()
        probes = []
        totals, effective_edits = {}, 0
        paired_count, paired_totals = 0, {}
        for step in range(settings['steps_per_epoch']):
            items = _sample_pairs(datasets, classes, pair_rng, settings['pairs_per_step'])
            images = [item['img'] for item in items]
            masks = torch.stack([item['img_mask'][0] for item in items]) > 0.5
            base = None
            if isinstance(model.head, CrossEvidenceHead):
                extracted, base = zip(*(cross_inputs(model, im.unsqueeze(0)) for im in images))
            else:
                extracted = [model._dino_inputs(image.unsqueeze(0)) for image in images]
            donors = [feats[-1] for feats, _, _ in extracted]
            features = [torch.cat(layer) for layer in zip(*(features for _, features, _ in extracted))]
            tokens = torch.cat([regions for _, _, regions in extracted])
            guided = joint and guidance is not None
            if guided:
                projected = model.head.project(features)
                image_local = local = model.head.local_logits(projected)
                structure = model.head.structure_logits(torch.stack(projected).mean(0))
            else:
                local, structure, image_local = model.task_outputs(features)
            if epoch == step == 0 and isinstance(model.head, CrossEvidenceHead):
                with torch.no_grad():
                    raw = SharedEvidenceHead.project(model.head, features[:2])
                    torch.testing.assert_close(model.head.project(features), raw)
            if epoch == step == 0 and isinstance(model.head, TaskAdapterHead):
                with torch.no_grad():
                    initial = SharedEvidenceHead.forward(model.head, features)
                    torch.testing.assert_close((local, structure), initial)
            labels = masks[:, None].to(local)
            size = masks.shape[-2:]
            terms = {'structure_mask': focal_dice_loss(resize_logits(structure, size), labels)}
            if v2:
                with torch.no_grad():
                    if base is None:
                        base, anchors = [], []
                        for image in images:
                            batch = image.unsqueeze(0)
                            encoded = model.scorer.encode_layers(batch)
                            if guided:
                                anchors.append(guidance.anchors(encoded))
                            base.append(next(model._z0(batch, model.arms, encoded=encoded)))
                            del encoded
                if guided:
                    terms['anchor_margin'] = guidance(projected, torch.cat(anchors), labels, anchor_rng)
                dense = [_pixel_loss(logit[None], item, z0, threshold, settings['hard_weight'])
                         for logit, item, (_, z0, _) in zip(local, items, base)]
                terms['local_mask'] = torch.stack([value for value in dense if value is not None]).mean()
                peaks = patch_score(image_local, model.config['patch_ratio'])
                terms['local_rank'] = _rank(peaks[0::2], peaks[1::2])
            else:
                terms['local_mask'] = focal_dice_loss(resize_logits(local, size), labels)
            relation = model.evidence.relation_score(tokens)
            terms['relation'] = _rank(relation[0::2], relation[1::2])
            image, mask = structure_edit(images[0], donors[0], edit_rng.choice(STRUCTURE_OPERATIONS),
                                         edit_rng, grid=edit_rng.choice(settings['edit_grids']))
            if mask.sum().item() >= settings['min_edit_pixels']:
                _, edit_features, edit_tokens = model.view_inputs(image.unsqueeze(0))
                edited_local, edited_structure = model.head(edit_features)
                terms['structure_edit'] = focal_dice_loss(resize_logits(edited_structure, size), mask[None].to(local))
                edited_relation = model.evidence.relation_score(edit_tokens)
                terms['relation_edit'] = _rank(relation[0:1], edited_relation)
                effective_edits += 1
            loss = (0.5 * (terms['local_mask'] + terms['structure_mask']) + 0.5 * terms['relation']
                    + settings['edit_weight'] * terms.get('structure_edit', 0.)
                    + 0.5 * terms.get('relation_edit', 0.))
            if v2:
                loss = loss + settings['local_rank_weight'] * terms['local_rank']
            if joint:
                if 'cf_weight' in settings and 'relation_edit' in terms:
                    from zero_shot.counterfactual import intervention_loss
                    paired = intervention_loss(
                        model, images[0], image, mask, (local[:1], relation[:1], base[0][2]),
                        (edited_local, edited_relation), settings, intervention_rng)
                    if paired is not None:
                        loss = loss + paired[0]
                        paired_count += 1
                        for key, value in paired[1].items():
                            paired_totals[key] = paired_totals.get(key, 0.) + float(value.detach())
                if settings.get('attention_weight', 0):
                    attn, spatial = region_losses(model.evidence, tokens, image_local, labels)
                    terms.update(query_region=attn, local_region=spatial)
                    loss = loss + settings['attention_weight'] * (attn + spatial)
                if guided:
                    aux = terms['anchor_margin']
                    if step == 0:
                        weights = [p.weight for p in model.head.projections] + [r.weight for r in guidance.readers]
                        for grad in torch.autograd.grad(aux, weights, retain_graph=True):
                            if not torch.isfinite(grad).all():
                                raise RuntimeError('Non-finite anchor supervision gradient')
                    loss = loss + settings['guidance_weight'] * aux
                g_batch = None
                if v2 and g_active:
                    g_batch = reader, _pairs(pools, classes, settings['hard_count'], hard_rng)
                extra = _joint_losses(model, relation_reader, images, masks, (local, structure), image_local, tokens,
                                      relation, donors, settings, view_rng, base=base,
                                      background_teacher=reader.head(features) if v2 else None, g_batch=g_batch)
                g_loss = 0.
                if g_active:
                    g_loss = extra['g_rank'] + settings['anchor_weight'] * extra['g_anchor']
                if g_active and step == 0 and (v2 or epoch == settings['warmup_epochs']):
                    projected, pixel, relation_grad = torch.autograd.grad(
                        g_loss, (model.clue_projection.weight, model.head.projections[0].weight,
                                 model.evidence.region_projection.weight), retain_graph=True, allow_unused=True)
                    if projected is None or not torch.isfinite(projected).all() or pixel is not None or relation_grad is not None:
                        raise RuntimeError('G loss must update only the region projection')
                loss = (loss + extra['f_rank'] + settings['anchor_weight'] * extra['f_anchor'] + g_loss
                        + settings['region_weight'] * extra['small_region']
                        + settings['background_weight'] * extra['background_consistency'])
                terms.update(extra)
                if model.split_image and epoch == settings['warmup_epochs'] and step == 0:
                    rank = terms['local_rank'] + extra['f_rank'] + extra['f_anchor']
                    grads = torch.autograd.grad(rank, (model.head.local_readouts[0].weight,
                                                       model.head.local_adapter[-1].weight,
                                                       model.head.structure_adapter[-1].weight),
                                                allow_unused=True, retain_graph=True)
                    if grads[0] is None or any(g is not None for g in grads[1:]):
                        raise RuntimeError('Image ranking must bypass both pixel adapters')
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite joint stage-3 loss')
            if settings.get('probe_interval') and step % settings['probe_interval'] == 0:
                probes.append(probe_gradients(model.head, terms, settings))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if epoch == step == 0 and isinstance(model.head, TaskAdapterHead):
                for adapter in (model.head.local_adapter, model.head.structure_adapter):
                    grad = adapter[-1].weight.grad
                    if grad is None or not torch.isfinite(grad).all():
                        raise RuntimeError('Missing or non-finite task adapter gradient')
            if isinstance(model.head, CrossEvidenceHead) and step == 0:
                for block in model.head.cross:
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in block.parameters()):
                        raise RuntimeError('Invalid cross-attention gradient')
            optimizer.step()
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.) + float(value.detach())
        losses = {key: value / settings['steps_per_epoch'] for key, value in totals.items()}
        history.append({'phase': 'joint' if joint else 'warmup', 'losses': losses, 'effective_edits': effective_edits})
        if joint and 'cf_weight' in settings:
            if not paired_count:
                raise RuntimeError('No visible V8 edits in joint epoch')
            history[-1]['intervention'] = dict(
                {k: v / paired_count for k, v in paired_totals.items()}, count=paired_count)
        if v2:
            history[-1].update(g_active=g_active, head_lr=optimizer.param_groups[0]['lr'],
                               relation_lr=optimizer.param_groups[1]['lr'],
                               hard_pairs=settings['steps_per_epoch'] if g_active else 0)
        if isinstance(model.head, CrossEvidenceHead):
            history[-1]['cross_gamma'] = [float(block.gamma.detach()) for block in model.head.cross]
        if probes:
            history[-1]['gradient_stats'] = summarize_probes(probes)
        print(f'Stage 3 epoch {epoch + 1}: {history[-1]}', flush=True)
    if not any(row['effective_edits'] for row in history):
        raise RuntimeError('Joint stage 3 did not produce usable structure edits')
    details = {'epochs': history, 'calibration_paths': [row['img_path'] for row in normals],
               'training_counts': {cls: len(rows) for cls, rows in groups.items()},
               'calibration': model.calibration, 'structure_stats': model.structure_stats}
    if v2:
        details['source_hard_threshold'] = threshold
        details.update(recalibrate(model, root, manifest, holdout, settings, details['calibration_paths']))
    return details
