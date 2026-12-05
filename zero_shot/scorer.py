"""Single-image CLIP scorer (Z0 baseline, no bank, no cross-image state).

Loads a VisualAD checkpoint and produces per-layer CLIP
anomaly maps for *one* image, then a fused map ``Z0`` and its top-1% score.
Nothing here touches other images, DINO memory or the test stream.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import VisualAD_lib
from utils.anomaly_detection import patch_token_margin, resize_patch_margin
from utils.scoring import reduce_anomaly_map


def consistency_fusion(anomaly_maps_list, eps=1e-8):
    """Spatial-consistency weighted layer fusion (same as legacy test.py)."""
    n = len(anomaly_maps_list)
    if n == 1:
        return anomaly_maps_list[0]
    M = torch.stack(anomaly_maps_list, dim=0)  # [L,H,W]
    local_mean = F.avg_pool2d(M.unsqueeze(1), 5, 1, 2).squeeze(1)
    local_var = F.avg_pool2d((M.unsqueeze(1) - local_mean.unsqueeze(1)) ** 2, 5, 1, 2).squeeze(1)
    consistency = 1.0 / (1.0 + local_var)
    weights = F.softmax(consistency.view(n, -1).mean(dim=-1) / 0.5, dim=0)
    return (weights.view(n, 1, 1) * M).sum(dim=0)


class CLIPScorer:
    def __init__(self, checkpoint_path, device='cuda:0', restore_ln_post=True):
        self.device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.backbone = ckpt.get('backbone', 'ViT-L/14@336px')
        self.image_size = ckpt.get('image_size', 518)
        self.features_list = ckpt.get('features_list', [6, 12, 18, 24])

        model, _ = VisualAD_lib.load(self.backbone, device=self.device)
        model.eval().to(self.device)
        self.model = model
        self.feature_dim = model.visual.embed_dim

        model.visual.anomaly_token.data = ckpt['anomaly_token'].to(self.device)
        model.visual.normal_token.data = ckpt['normal_token'].to(self.device)

        self.restored_ln_post = restore_ln_post and ckpt.get('ln_post_weight') is not None
        if self.restored_ln_post:
            model.visual.ln_post.load_state_dict({
                'weight': ckpt['ln_post_weight'],
                'bias': ckpt['ln_post_bias'],
            })

        self.layer_transforms = self._load_layer_transforms(ckpt)

        self.cross_attn = None
        if 'cross_attn' in ckpt:
            from utils.spatial_cross_attention import build_layer_adaptive_cross_attention
            cfg = ckpt.get('cross_attn_config', {})
            self.cross_attn = build_layer_adaptive_cross_attention(
                layers=self.features_list, embed_dim=self.feature_dim,
                num_anchors=cfg.get('num_anchors', 4),
                dropout=cfg.get('dropout', 0.1),
                res_scale_init=cfg.get('res_scale_init', 0.01),
            ).to(self.device)
            self.cross_attn.load_state_dict(ckpt['cross_attn'])
            self.cross_attn.eval()

        self.layer_anomaly_offsets = {k: v.to(self.device) for k, v in ckpt.get('layer_anomaly_offsets', {}).items()}
        self.layer_normal_offsets = {k: v.to(self.device) for k, v in ckpt.get('layer_normal_offsets', {}).items()}

        self.spatial_refiner = None
        if 'spatial_refiner' in ckpt:
            from utils.spatial_refinement import SpatialRefinement
            self.spatial_refiner = SpatialRefinement().to(self.device)
            self.spatial_refiner.load_state_dict(ckpt['spatial_refiner'])
            self.spatial_refiner.eval()

    def _load_layer_transforms(self, ckpt):
        layer_transforms = nn.ModuleDict()
        if 'layer_transforms' not in ckpt:
            return layer_transforms
        ltransforms = ckpt['layer_transforms']
        if '_shared_adapter' in ltransforms:
            from utils.feature_transform import SharedBottleneckAdapter
            from utils.training_utils import _LayerAdapterWrapper
            bn_dim = ckpt.get('bottleneck_dim', 64)
            adapter = SharedBottleneckAdapter(
                embed_dim=self.feature_dim, bottleneck=bn_dim,
                num_layers=len(self.features_list), init_scale=0.01).to(self.device)
            adapter.load_state_dict(ltransforms['_shared_adapter'])
            adapter.eval()
            for i, layer_id in enumerate(self.features_list):
                layer_transforms[f'layer_{layer_id}'] = _LayerAdapterWrapper(adapter, i)
        else:
            first = ltransforms[list(ltransforms.keys())[0]]
            has_norm = any('norm' in k for k in first.keys())
            if has_norm:
                from utils.feature_transform import ResidualMLPTransform as MLPClass
            else:
                from utils.feature_transform import FeatureTransformMLP as MLPClass
            for layer_name, sd in ltransforms.items():
                hidden = sd['mlp.0.weight'].shape[0]
                mlp = MLPClass(input_dim=self.feature_dim, hidden_dim=hidden,
                               output_dim=self.feature_dim, dropout=0.0).to(self.device)
                mlp.load_state_dict(sd)
                mlp.eval()
                layer_transforms[layer_name] = mlp
        return layer_transforms

    @torch.no_grad()
    def encode_layers(self, image):
        """Extract the frozen CLIP and SCA inputs to the layer transforms."""
        image = image.to(self.device)
        vo = self.model.encode_image(image, self.features_list)
        anomaly_features = vo['anomaly_features']
        normal_features = vo['normal_features']
        patch_tokens = vo['patch_tokens']
        patch_start_idx = vo['patch_start_idx']

        if self.cross_attn is not None:
            patch_features_list = [pt[:, patch_start_idx:, :] for pt in patch_tokens]
            adapted = self.cross_attn(anomaly_features, normal_features,
                                      patch_features_list, self.features_list)
            anomaly_features_list = [a['anomaly'] for a in adapted]
            normal_features_list = [a['normal'] for a in adapted]
        else:
            anomaly_features_list, normal_features_list = [], []
            for layer_id in self.features_list:
                ao = self.layer_anomaly_offsets.get(f'layer_{layer_id}',
                                                    torch.zeros(self.feature_dim, device=self.device))
                no = self.layer_normal_offsets.get(f'layer_{layer_id}',
                                                   torch.zeros(self.feature_dim, device=self.device))
                anomaly_features_list.append(anomaly_features + ao)
                normal_features_list.append(normal_features + no)

        return vo, anomaly_features_list, normal_features_list

    def layer_patch_margins(self, encoded, layer_transforms):
        """Yield each layer's native-grid margins and SAF-transformed patches."""
        vo, anomaly_features_list, normal_features_list = encoded
        for idx, patch_feature in enumerate(vo['patch_tokens']):
            an = F.normalize(anomaly_features_list[idx], dim=1, eps=1e-8)
            nn_ = F.normalize(normal_features_list[idx], dim=1, eps=1e-8)
            layer_id = self.features_list[idx]
            key = f'layer_{layer_id}'
            if key in layer_transforms:
                B, N, D = patch_feature.shape
                patch_feature = layer_transforms[key](patch_feature.view(-1, D)).view(B, N, D)
            patch = patch_feature[:, vo['patch_start_idx']:, :]
            yield layer_id, patch_token_margin(an, nn_, patch), patch

    def map_from_patch_margin(self, margin):
        amap = resize_patch_margin(margin, self.image_size)
        return self.spatial_refiner(amap) if self.spatial_refiner is not None else amap

    def layer_predictions(self, encoded, layer_transforms):
        """Yield each layer's batched anomaly map and aligned patch features."""
        for layer_id, margin, patch in self.layer_patch_margins(encoded, layer_transforms):
            yield layer_id, self.map_from_patch_margin(margin), patch

    @torch.no_grad()
    def layer_maps(self, image):
        """Return per-layer CPU maps, vision output and SAF-transformed patch grids."""
        encoded = self.encode_layers(image)
        maps, grids = [], {}
        for layer_id, amap, patch in self.layer_predictions(encoded, self.layer_transforms):
            B, Np, D = patch.shape
            g = int(round(Np ** 0.5))
            grids[layer_id] = patch.reshape(B, g, g, D).permute(0, 3, 1, 2).contiguous().cpu()
            maps.append(amap[0].cpu())
        return maps, encoded[0], grids

    def z0(self, layer_maps, mode='sum'):
        """Fuse layer maps into a single score map ``Z0`` (cpu [H,W])."""
        if mode == 'sum':
            return torch.stack([m.float() for m in layer_maps], 0).sum(0)
        if mode == 'consistency':
            return consistency_fusion([m.float() for m in layer_maps])
        raise ValueError(mode)

    @torch.no_grad()
    def predict(self, image, z0_mode='sum', topk_ratio=0.01):
        maps, vo, grids = self.layer_maps(image)
        z = self.z0(maps, mode=z0_mode)
        score = reduce_anomaly_map(z, mode='topk_mean', topk_ratio=topk_ratio)
        return {
            'map': z,
            'score': float(score.item()),
            'layer_maps': maps,
            'grids': grids,
            'cls_token': vo.get('class_features'),
        }


__all__ = ['CLIPScorer', 'consistency_fusion']
